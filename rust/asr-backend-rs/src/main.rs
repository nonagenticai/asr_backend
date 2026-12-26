//! asr-backend-rs — Whisper ASR over HTTP.
//!
//! Rust rewrite of the Python `asr_backend` launchd service (mini2, `:9201`,
//! reached in-cluster as `asr.test`). Same routes, same response shapes,
//! same licence/metering semantics. The engine changes from `mlx-whisper`
//! (Apple MLX) to whisper.cpp via `whisper-rs` with the Metal backend.

mod admission;
mod audio;
mod auth;
mod config;
mod cors;
mod error;
mod gpu_lock;
mod jobs;
mod metering;
mod metrics;
mod models;
mod routes;
mod srt;
mod whisper;

use std::sync::Arc;

use tracing_subscriber::EnvFilter;

use crate::admission::{AdmissionGate, TRANSCRIBE_LANE};
use crate::auth::{EntitlementPolicy, LicenceGate};
use crate::config::Config;
use crate::routes::AppState;
use crate::whisper::Engine;

/// `RUST_LOG` wins; otherwise the Python service's `LOG_LEVEL` (e.g. `INFO`)
/// sets the filter; otherwise `info`.
fn log_filter() -> EnvFilter {
    if let Ok(filter) = EnvFilter::try_from_default_env() {
        return filter;
    }
    if let Some(level) = std::env::var("LOG_LEVEL")
        .ok()
        .map(|level| level.trim().to_ascii_lowercase())
        .filter(|level| !level.is_empty())
        && let Ok(filter) = EnvFilter::try_new(level)
    {
        return filter;
    }
    EnvFilter::new("info")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(log_filter())
        .json()
        .init();

    let config = match Config::from_env() {
        Ok(c) => c,
        Err(e) => {
            // Refusing to boot is deliberate for the ENABLE_AUTH + missing
            // LICENSE_INTROSPECT_URL case: serving unauthenticated would be a
            // licence bypass, and a restart loop is more visible than a silent
            // one.
            tracing::error!(error = %e, "asr-backend-rs: configuration rejected");
            std::process::exit(2);
        }
    };

    tracing::info!(
        model = %config.model_path.display(),
        addr = %config.bind_addr,
        service = %config.service_name,
        version = %config.service_version,
        environment = %config.environment,
        auth_enabled = config.auth_enabled,
        entitlement_gate = config.entitlement_gate_enabled,
        cors_origins = config.cors_origins.len(),
        default_language = config.default_language.as_deref().unwrap_or(""),
        jobs_max_queued_per_tenant = config.jobs_max_queued_per_tenant,
        jobs_max_queued_global = config.jobs_max_queued_global,
        lane_active = config.transcribe_lane.max_active,
        lane_waiting = config.transcribe_lane.max_waiting,
        lane_wait_s = config.transcribe_lane.max_wait_s,
        "loading Whisper model"
    );

    let admission = Arc::new(AdmissionGate::new(TRANSCRIBE_LANE, config.transcribe_lane));
    let engine = Engine::load(
        &config.model_path,
        config.n_threads,
        config.transcribe_lane.max_active,
    )
    .map_err(|e| {
        tracing::error!(error = %e, "asr-backend-rs: engine load failed");
        e
    })?;

    let jobs = match config.jobs_database_url.clone() {
        Some(url) if !config.jobs_kinds.is_empty() => {
            match crate::jobs::Jobs::connect(
                &url,
                config.jobs_kinds.clone(),
                std::time::Duration::from_secs(config.jobs_retention_secs),
                std::time::Duration::from_secs(config.jobs_timeout_secs),
                config.jobs_max_queued_per_tenant,
                config.jobs_max_queued_global,
            )
            .await
            {
                Ok(jobs) => {
                    tracing::info!(kinds = ?jobs.kinds(), "async transcription jobs enabled");
                    Some(Arc::new(jobs))
                }
                Err(err) => {
                    tracing::error!(error = %err, "async jobs disabled (sync routes unaffected)");
                    None
                }
            }
        }
        _ => None,
    };

    let gate = {
        let gate = LicenceGate::new(
            config.license_introspect_url.clone(),
            config.auth_enabled,
            config.auth_delegating_subjects.clone(),
        );
        if config.entitlement_gate_enabled {
            let active_url_base = config
                .w2v_licenses_url
                .clone()
                .or_else(|| {
                    config
                        .license_introspect_url
                        .strip_suffix("/license/introspect")
                        .map(str::to_owned)
                })
                .unwrap_or_default()
                .trim_end_matches('/')
                .to_owned();
            if active_url_base.is_empty() {
                // Armed without a URL is fail-closed, never "gate off": every
                // entitlement check answers 503 license_unavailable.
                tracing::error!(
                    "W2V_LICENSE_GATE_ENABLED is set but W2V_LICENSES_URL is missing: \
                     every gated request will answer 503 license_unavailable"
                );
            } else {
                tracing::info!(
                    licenses_url = %active_url_base,
                    app_keys = ?config.entitlement_app_keys,
                    token_app_keys = ?config.entitlement_token_app_keys,
                    "licence entitlement gate armed"
                );
            }
            gate.with_entitlement(EntitlementPolicy {
                app_keys: config.entitlement_app_keys.clone(),
                token_app_keys: config.entitlement_token_app_keys.clone(),
                active_url_base,
            })
        } else {
            gate
        }
    };

    let state = Arc::new(AppState {
        metrics: Arc::new(crate::metrics::Metrics::default()),
        started: std::time::Instant::now(),
        engine,
        gate,
        admission,
        config,
        jobs,
    });

    crate::jobs::start(Arc::clone(&state));
    let app = routes::router(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind(&state.config.bind_addr).await?;
    tracing::info!(addr = %state.config.bind_addr, "asr-backend-rs listening");

    let shutdown_state = Arc::clone(&state);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            // Stop admitting new work while in-flight requests drain.
            shutdown_state.admission.close();
        })
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received");
}
