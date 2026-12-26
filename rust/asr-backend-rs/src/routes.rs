//! HTTP surface.
//!
//! Three faces, one engine:
//!
//! * `/api/transcribe`, `/api/models` — the w2v contract the Python service
//!   serves today (`src/routers/asr_routes.py` mounts its router at `/api`).
//!   Every live caller uses these paths, so they are the drop-in surface.
//! * `/transcribe`, `/models` — the same handlers, un-prefixed. Kept because
//!   this crate shipped them and a probe that hard-codes them should not break.
//! * `/v1/audio/transcriptions` — the OpenAI shape, so an app can point at this
//!   service or at a commercial vendor with the same client code. This is the
//!   route the service was missing entirely.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{HeaderMap, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};

use crate::auth::LicenceGate;
use crate::config::Config;
use crate::error::AppError;
use crate::metrics::Metrics;
use crate::models::{
    HealthResponse, ModelInfo, ModelsResponse, OpenAiSegment, OpenAiTranscription,
    OpenAiVerboseTranscription, TranscriptionResponse, Usage,
};
use crate::srt::to_srt;
use crate::whisper::{Engine, TranscribeOptions, Transcript};

pub struct AppState {
    pub engine: Engine,
    pub gate: LicenceGate,
    pub config: Config,
    /// Scrape counters — see `metrics.rs` for why this route must exist.
    pub metrics: Arc<Metrics>,
    /// GPU admission lane `transcribe` (w2v_common parity).
    pub admission: Arc<crate::admission::AdmissionGate>,
    /// For `process_start_time_seconds`.
    pub started: std::time::Instant,
    /// Async transcription jobs (Postgres-backed); `None` when disabled.
    pub jobs: Option<Arc<crate::jobs::Jobs>>,
}

pub fn router(state: Arc<AppState>) -> Router {
    let max = state.config.max_audio_bytes;
    // The outer body limit must admit the base64-expanded JSON of a max-size
    // audio file (`/v1/jobs`) plus the envelope; the exact audio cap is
    // enforced after decoding in `Form::take_audio` / `jobs::execute`.
    let body_limit = max
        .saturating_mul(4)
        .saturating_div(3)
        .saturating_add(1024 * 1024);
    Router::new()
        .route("/health", get(health))
        .route("/health/live", get(health_live))
        .route("/health/ready", get(health_ready))
        .route("/metrics", get(metrics))
        .route("/models", get(models))
        .route("/api/models", get(models))
        .route("/transcribe", post(transcribe_api))
        .route("/api/transcribe", post(transcribe_api))
        .route("/v1/audio/transcriptions", post(transcribe_openai))
        // Async transcription jobs: same contract as the mlx-inference-server
        // hosts (POST/GET/DELETE /v1/jobs).
        .route("/v1/jobs", post(crate::jobs::create))
        .route(
            "/v1/jobs/{id}",
            get(crate::jobs::get).delete(crate::jobs::cancel),
        )
        // The outer layer is the coarse bound (see `body_limit`); the audio
        // cap itself is enforced on the decoded bytes and answers the JSON 413
        // envelope.
        .layer(DefaultBodyLimit::max(body_limit))
        // CORS answers preflight OPTIONS before any handler or auth runs (the
        // edge ext-authz filter forwards preflights expecting this); the
        // request-id layer wraps it so every response — preflight included —
        // carries X-Request-ID, and an error envelope reuses that id.
        .layer(axum::middleware::from_fn_with_state(
            crate::cors::CorsConfig::new(state.config.cors_origins.clone()),
            crate::cors::cors_middleware,
        ))
        .layer(axum::middleware::from_fn(
            crate::cors::request_id_middleware,
        ))
        .with_state(state)
}

async fn health(State(st): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(health_body(&st, "healthy"))
}

async fn health_live(State(st): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(health_body(&st, "healthy"))
}

async fn health_ready(State(st): State<Arc<AppState>>) -> Json<HealthResponse> {
    // The engine is loaded in the startup path before the listener binds, so
    // reaching this handler at all means the model is resident.
    Json(health_body(&st, "ready"))
}

/// `GET /metrics` — Prometheus scrape, unauthenticated (see `metrics.rs`).
async fn metrics(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let job_snapshot = st.jobs.as_ref().map(|jobs| jobs.metrics().snapshot());
    let lock_snapshot = st
        .config
        .gpu_lock_file
        .as_ref()
        .map(|_| st.metrics.gpu_lock_snapshot());
    let admission = st.admission.snapshot();
    let body = st.metrics.render_full(
        st.started,
        &st.engine.model_name,
        &st.config.service_version,
        &st.config.device,
        job_snapshot.as_deref(),
        lock_snapshot.as_ref(),
        Some(&admission),
    );
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

fn health_body(st: &AppState, status: &str) -> HealthResponse {
    HealthResponse {
        status: status.to_string(),
        service: st.config.service_name.clone(),
        version: st.config.service_version.clone(),
        device: st.config.device.clone(),
        models_loaded: vec![st.engine.model_name.clone()],
    }
}

async fn models(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<ModelsResponse>, AppError> {
    // Python gates this route with the same middleware as transcription
    // (measured: 401 without a token), so a caller cannot enumerate the model
    // surface anonymously.
    let _identity = st.gate.authenticate(&headers).await?;
    Ok(Json(ModelsResponse {
        current: ModelInfo {
            backend: "whisper-rs".to_string(),
            model: st.engine.model_name.clone(),
            device: st.config.device.clone(),
            compute_type: None,
            loaded: true,
        },
        available_sizes: vec![
            "tiny".into(),
            "base".into(),
            "small".into(),
            "medium".into(),
            "large-v2".into(),
            "large-v3".into(),
            "large-v3-turbo".into(),
        ],
    }))
}

/// Everything the multipart body can carry, across both surfaces.
#[derive(Default)]
struct Form {
    file: Option<(Vec<u8>, Option<String>)>,
    language: Option<String>,
    prompt: Option<String>,
    word_timestamps: Option<bool>,
    return_srt: Option<bool>,
    response_format: Option<String>,
}

impl Form {
    fn take_audio(self, max_audio_bytes: usize) -> Result<(Vec<u8>, Option<String>), AppError> {
        let (bytes, ext) = self
            .file
            .ok_or_else(|| AppError::BadRequest("Empty audio payload".into()))?;
        if bytes.is_empty() {
            return Err(AppError::BadRequest("Empty audio payload".into()));
        }
        if bytes.len() > max_audio_bytes {
            return Err(AppError::PayloadTooLarge(format!(
                "audio payload exceeds ASR_MAX_AUDIO_BYTES ({max_audio_bytes} bytes)"
            )));
        }
        Ok((bytes, ext))
    }
}

async fn read_form(mut multipart: Multipart) -> Result<Form, AppError> {
    let mut form = Form::default();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("malformed multipart body: {e}")))?
    {
        let Some(name) = field.name().map(str::to_string) else {
            continue;
        };
        match name.as_str() {
            "file" => {
                let ext = field
                    .file_name()
                    .and_then(|f| std::path::Path::new(f).extension())
                    .and_then(|e| e.to_str())
                    .map(str::to_string);
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("could not read upload: {e}")))?;
                form.file = Some((data.to_vec(), ext));
            }
            "language" => {
                let v = text_field(field).await?;
                if !v.trim().is_empty() {
                    form.language = Some(v);
                }
            }
            "prompt" => {
                let v = text_field(field).await?;
                if !v.trim().is_empty() {
                    form.prompt = Some(v);
                }
            }
            "word_timestamps" => {
                form.word_timestamps = Some(parse_bool(&text_field(field).await?, true))
            }
            "return_srt" => form.return_srt = Some(parse_bool(&text_field(field).await?, false)),
            "response_format" => {
                let v = text_field(field).await?;
                if !v.trim().is_empty() {
                    form.response_format = Some(v);
                }
            }
            _ => {
                // Drain unknown fields (`model`, `timestamp_granularities[]`,
                // ...) so the parser does not stall. `model` is deliberately
                // ignored: the engine serves exactly one checkpoint, and
                // echoing a caller-supplied name back would claim we loaded
                // something we did not.
                let _ = field.bytes().await;
            }
        }
    }
    Ok(form)
}

async fn text_field(field: axum::extract::multipart::Field<'_>) -> Result<String, AppError> {
    field
        .text()
        .await
        .map_err(|e| AppError::BadRequest(format!("bad form field: {e}")))
}

/// `POST /api/transcribe` — the w2v contract, unchanged.
async fn transcribe_api(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Json<TranscriptionResponse>, AppError> {
    // Authenticate BEFORE reading the body: a request that will be rejected
    // must cost nothing, the same ordering the Python route documents.
    let identity = st.gate.authenticate(&headers).await?;
    let form = read_form(multipart).await?;

    // Form default matches the Python signature; `false` skips token
    // timestamps entirely, which is most of the decode cost on a long file.
    let word_timestamps = form.word_timestamps.unwrap_or(true);
    let return_srt = form.return_srt.unwrap_or(false);
    let language = st.config.resolve_language(form.language.clone());
    let prompt = form.prompt.clone();

    let result = run(
        &st,
        &identity,
        form,
        TranscribeOptions {
            language,
            word_timestamps,
            prompt,
        },
    )
    .await?;

    let srt = return_srt.then(|| to_srt(&result.segments));

    Ok(Json(TranscriptionResponse {
        backend: "whisper-rs".to_string(),
        model: st.engine.model_name.clone(),
        language: result.language,
        duration: result.duration,
        text: result.text,
        segments: result.segments,
        srt,
    }))
}

/// `POST /v1/audio/transcriptions` — the OpenAI shape.
async fn transcribe_openai(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Response, AppError> {
    let identity = st.gate.authenticate(&headers).await?;
    let form = read_form(multipart).await?;

    let format = form
        .response_format
        .clone()
        .unwrap_or_else(|| "json".to_string());
    let format = format.trim().to_ascii_lowercase();
    match format.as_str() {
        "json" | "text" | "verbose_json" | "srt" => {}
        other => {
            return Err(AppError::BadRequest(format!(
                "response_format '{other}' is not supported; use json, text, verbose_json or srt"
            )));
        }
    }

    let language = st.config.resolve_language(form.language.clone());
    let prompt = form.prompt.clone();
    let result = run(
        &st,
        &identity,
        form,
        TranscribeOptions {
            language,
            word_timestamps: false,
            prompt,
        },
    )
    .await?;

    let body = match format.as_str() {
        "text" => (
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            result.text.clone(),
        )
            .into_response(),
        "srt" => (
            [(header::CONTENT_TYPE, "application/x-subrip; charset=utf-8")],
            to_srt(&result.segments),
        )
            .into_response(),
        "verbose_json" => Json(OpenAiVerboseTranscription {
            task: "transcribe",
            language: result.language.clone(),
            duration: result.duration,
            text: result.text.clone(),
            segments: result.segments.iter().map(OpenAiSegment::from).collect(),
            usage: Usage {
                kind: "duration",
                seconds: result.duration,
            },
        })
        .into_response(),
        _ => Json(OpenAiTranscription {
            text: result.text.clone(),
            usage: Usage {
                kind: "duration",
                seconds: result.duration,
            },
        })
        .into_response(),
    };
    Ok(body)
}

/// Decode, transcribe, record, meter — identical for both sync surfaces.
async fn run(
    st: &AppState,
    identity: &crate::auth::Identity,
    form: Form,
    opts: TranscribeOptions,
) -> Result<Transcript, AppError> {
    let (raw, ext) = form.take_audio(st.config.max_audio_bytes)?;
    let started = std::time::Instant::now();
    let result = match transcribe_audio(st, raw, ext, opts, None).await {
        Ok(transcript) => transcript,
        Err(err) => {
            record_failure(&st.metrics, &err);
            return Err(err);
        }
    };
    let latency_ms = started.elapsed().as_millis() as u64;
    record_success(
        st,
        identity,
        result.duration,
        result.language.as_deref(),
        result.segments.len(),
        latency_ms,
    );
    Ok(result)
}

/// Count one successful transcription and emit its cost event. Callers invoke
/// this only after the outcome is final: for an async job that means AFTER
/// `finish()` stored `succeeded` (a job a late DELETE turns into `cancelled`
/// stores no result and must not be billed or counted).
pub(crate) fn record_success(
    st: &AppState,
    identity: &crate::auth::Identity,
    duration: f64,
    language: Option<&str>,
    segments: usize,
    latency_ms: u64,
) {
    st.metrics.record(duration);
    tracing::info!(
        tenant_id = %identity.tenant_id,
        licence_id = identity.licence_id.as_deref().unwrap_or(""),
        subject_id = identity.subject_id.as_deref().unwrap_or(""),
        duration_s = duration,
        latency_ms,
        segments,
        "asr.transcribed"
    );

    // Fire-and-forget metering, mirroring w2v_common.metering: a metering
    // failure must never fail a transcription that already succeeded.
    if let Some(url) = st.config.metering_redis_url.clone() {
        let metrics = Arc::clone(&st.metrics);
        let event = crate::metering::CostEvent {
            tenant_id: identity.tenant_id.clone(),
            licence_id: identity.licence_id.clone(),
            subject_id: identity.subject_id.clone(),
            audio_seconds: duration,
            latency_ms,
            model: st.engine.model_name.clone(),
            language: language.map(str::to_string),
        };
        tokio::spawn(async move {
            if let Err(err) = crate::metering::emit_cost_event(&url, &event).await {
                metrics.record_metering_failure();
                tracing::warn!(error = %err, "metering: cost event emit failed");
            }
        });
    }
}

/// Count a failed transcription. Admission refusals carry their own
/// `gpu_admission_rejected_total`; client errors are not transcription
/// failures; timeouts/cancels get their own counter.
pub(crate) fn record_failure(metrics: &Metrics, err: &AppError) {
    match err {
        AppError::GatewayTimeout(message) => {
            metrics.record_timeout();
            tracing::warn!(error = %message, "asr.transcription timed out or was cancelled");
        }
        AppError::GpuBusy { .. }
        | AppError::BadRequest(_)
        | AppError::PayloadTooLarge(_)
        | AppError::NotFound(_) => {}
        other => {
            metrics.record_failure();
            tracing::warn!(error = %other, "asr.transcription failed");
        }
    }
}

/// Set the shared cancel flag unless disarmed (covers timeout and the caller
/// disconnecting: dropping the handler future drops the guard).
struct CancelGuard {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl CancelGuard {
    fn new(flag: Arc<AtomicBool>) -> Self {
        Self { flag, armed: true }
    }
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Relaxed);
        }
    }
}

/// Decode + transcribe one uploaded clip under the server ceiling
/// (`ASR_REQUEST_TIMEOUT_SECS`, default 480 s, measured from entry so audio
/// decode + queue + GPU-lock wait all count), admitted through the
/// `transcribe` GPU lane and serialised behind the shared mini2 GPU lock
/// (`GPU_LOCK_FILE`). `cancel` lets a caller abort the decode (an async job
/// cancelled via DELETE); without one a fresh flag is made and set on timeout
/// or caller disconnect.
///
/// The admission slot and GPU-lock guard are moved into the engine's blocking
/// decode task, so they are released only when the decode really returns — not
/// when a timeout or disconnect drops this future. Metrics/metering are NOT
/// recorded here; callers do it once the outcome is known to be a success.
pub(crate) async fn transcribe_audio(
    st: &AppState,
    raw: Vec<u8>,
    ext: Option<String>,
    opts: TranscribeOptions,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Transcript, AppError> {
    let entry = tokio::time::Instant::now();
    let deadline = entry + Duration::from_secs(st.config.request_timeout_secs);

    if raw.len() > st.config.max_audio_bytes {
        return Err(AppError::PayloadTooLarge(format!(
            "audio payload exceeds ASR_MAX_AUDIO_BYTES ({} bytes)",
            st.config.max_audio_bytes
        )));
    }
    // The decoded-audio work counts against the same request ceiling as the
    // queue wait and the decode (a pathological upload must not run past
    // ASR_REQUEST_TIMEOUT_SECS while the handler waits on it).
    let audio = match tokio::time::timeout_at(
        deadline,
        tokio::task::spawn_blocking(move || crate::audio::decode_to_16k_mono(&raw, ext.as_deref())),
    )
    .await
    {
        Ok(joined) => {
            joined.map_err(|e| AppError::Internal(format!("decode task failed: {e}")))??
        }
        Err(_) => {
            return Err(AppError::GatewayTimeout(format!(
                "transcription did not finish within {} s (ASR_REQUEST_TIMEOUT_SECS)",
                st.config.request_timeout_secs
            )));
        }
    };

    let cancel = cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let cancel_guard = CancelGuard::new(Arc::clone(&cancel));

    let permit = match tokio::time::timeout_at(deadline, st.admission.acquire()).await {
        Ok(Ok(permit)) => permit,
        Ok(Err(crate::admission::AdmissionError::Busy { retry_after_s, .. })) => {
            return Err(AppError::GpuBusy {
                lane: st.admission.lane().to_string(),
                retry_after_s,
            });
        }
        Ok(Err(crate::admission::AdmissionError::Closed)) => {
            return Err(AppError::ServiceUnavailable(
                "GPU admission gate is shutting down".into(),
            ));
        }
        Err(_) => {
            return Err(AppError::GatewayTimeout(format!(
                "transcription did not finish within {} s (ASR_REQUEST_TIMEOUT_SECS)",
                st.config.request_timeout_secs
            )));
        }
    };

    if cancel.load(Ordering::Relaxed) {
        permit.release_without_record();
        return Err(AppError::GatewayTimeout(
            "transcription was cancelled".into(),
        ));
    }

    let gpu_guard = if let Some(path) = st.config.gpu_lock_file.as_deref() {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            permit.release_without_record();
            return Err(AppError::GatewayTimeout(format!(
                "transcription did not finish within {} s (ASR_REQUEST_TIMEOUT_SECS)",
                st.config.request_timeout_secs
            )));
        }
        let wait = Duration::from_secs(st.config.gpu_lock_wait_secs).min(remaining);
        match crate::gpu_lock::acquire(path, wait, Some(st.metrics.as_ref())).await {
            Ok(guard) => Some(guard),
            Err(crate::gpu_lock::GpuLockError::Busy(wait)) => {
                permit.release_without_record();
                return Err(AppError::ServiceUnavailable(format!(
                    "ASR GPU lock busy for {wait:?} ({path})"
                )));
            }
            Err(crate::gpu_lock::GpuLockError::Io(e)) => {
                permit.release_without_record();
                return Err(AppError::ServiceUnavailable(format!(
                    "ASR GPU lock error: {e}"
                )));
            }
        }
    } else {
        None
    };

    let result = match tokio::time::timeout_at(
        deadline,
        st.engine
            .transcribe(audio, opts, Arc::clone(&cancel), (permit, gpu_guard)),
    )
    .await
    {
        Ok(Ok(transcript)) => {
            cancel_guard.disarm();
            transcript
        }
        Ok(Err(err)) => return Err(err),
        Err(_) => {
            return Err(AppError::GatewayTimeout(format!(
                "transcription did not finish within {} s (ASR_REQUEST_TIMEOUT_SECS)",
                st.config.request_timeout_secs
            )));
        }
    };

    Ok(result)
}

fn parse_bool(v: &str, default: bool) -> bool {
    match v.trim().to_ascii_lowercase().as_str() {
        "" => default,
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_form_booleans_the_way_pydantic_does() {
        assert!(parse_bool("true", false));
        assert!(parse_bool(" TRUE ", false));
        assert!(parse_bool("1", false));
        assert!(parse_bool("yes", false));
        assert!(!parse_bool("false", true));
        assert!(!parse_bool("0", true));
        // An unparseable value falls back to the field default rather than a
        // 422 — the Python form field has a default for exactly this case.
        assert!(parse_bool("maybe", true));
    }

    #[test]
    fn an_openai_segment_is_the_subset_of_ours() {
        use crate::models::{TranscriptSegment, TranscriptWord};
        let s = TranscriptSegment {
            id: 3,
            start: 1.5,
            end: 2.25,
            text: " hello world ".into(),
            words: vec![TranscriptWord {
                start: 1.5,
                end: 1.8,
                word: "hello".into(),
                probability: Some(0.9),
            }],
            avg_logprob: None,
            no_speech_prob: Some(0.01),
        };
        let o: OpenAiSegment = (&s).into();
        assert_eq!(o.id, 3);
        assert_eq!(o.text, "hello world");
        let json = serde_json::to_value(&o).unwrap();
        assert_eq!(
            json.as_object().unwrap().keys().collect::<Vec<_>>(),
            vec!["end", "id", "start", "text"]
        );
    }

    /// The shape strata-ingest decodes: it bills from `usage.seconds`, and a
    /// verbose_json body without it records `usage_unknown` with 0 units. The
    /// Python provider (`mlx_api`) emits it, so this is parity, not an extra.
    #[test]
    fn verbose_json_carries_the_usage_block_a_billing_caller_reads() {
        let body = OpenAiVerboseTranscription {
            task: "transcribe",
            language: Some("en".into()),
            duration: 4.25,
            text: "hello".into(),
            segments: vec![OpenAiSegment {
                id: 0,
                start: 0.0,
                end: 4.25,
                text: "hello".into(),
            }],
            usage: Usage {
                kind: "duration",
                seconds: 4.25,
            },
        };
        let json = serde_json::to_value(&body).unwrap();
        assert_eq!(
            json["usage"],
            serde_json::json!({"type": "duration", "seconds": 4.25})
        );
        assert!(json["usage"]["seconds"].as_f64().unwrap() > 0.0);
        assert_eq!(json["segments"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn the_usage_block_matches_the_openai_audio_shape() {
        let json = serde_json::to_value(Usage {
            kind: "duration",
            seconds: 12.5,
        })
        .unwrap();
        assert_eq!(
            json,
            serde_json::json!({"type": "duration", "seconds": 12.5})
        );
    }
}
