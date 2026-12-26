//! Runtime configuration, mirroring the Python service's pydantic settings.
//!
//! Every value that the Python service read from the environment is read here
//! under the SAME name, so the existing `host-config-sync` ConfigMap
//! (`asr-backend-env`) keeps working unchanged. Only the two path settings
//! differ, because they name an mlx-whisper repo and a whisper.cpp GGUF
//! respectively and cannot be the same string.

use std::env;
use std::path::PathBuf;

use crate::admission::{LaneConfig, TRANSCRIBE_LANE};

#[derive(Debug, Clone)]
pub struct Config {
    pub bind_addr: String,
    /// whisper.cpp GGUF checkpoint. The Python service pointed `ASR_MODEL` at a
    /// HuggingFace *mlx* repo (`mlx-community/whisper-large-v3-mlx`), which
    /// whisper.cpp cannot load — a GGUF path is required instead.
    pub model_path: PathBuf,
    pub n_threads: i32,
    /// Same cap the Python route enforced before reading the body.
    pub max_audio_bytes: usize,
    pub auth_enabled: bool,
    pub license_introspect_url: String,
    pub metering_redis_url: Option<String>,
    pub service_name: String,
    pub service_version: String,
    /// Reported by `/health`. whisper.cpp on these hosts is Metal-backed, which
    /// is what the field means; the Python service reported `unified` because
    /// MLX shares memory with the GPU.
    pub device: String,
    /// `AUTH_DELEGATING_SUBJECTS`: comma-separated credential subjects allowed
    /// to stamp `X-Effective-Tenant-Id`. Empty = nobody may delegate.
    pub auth_delegating_subjects: Vec<String>,
    /// `W2V_LICENSE_GATE_ENABLED` — the *entitlement* gate (app keys, the
    /// `/licenses/active` lookup). When unset the service resolves identity
    /// (licence → tenant, 401/503) and stops there, exactly as before. When
    /// armed, an active licence whose app key is not accepted — or whose record
    /// is not live — must additionally pass the entitlement verdict (402
    /// `license_<state>` / 503 `license_unavailable`).
    pub entitlement_gate_enabled: bool,
    /// `W2V_LICENSES_URL`: licences service base for the `/licenses/active`
    /// lookup. When unset, derived from `LICENSE_INTROSPECT_URL` by stripping
    /// its `/license/introspect` suffix; an armed gate with neither fails
    /// closed (503 `license_unavailable`).
    pub w2v_licenses_url: Option<String>,
    /// `W2V_LICENSE_GATE_APP_KEYS` (default `w2v`): the app keys the gate
    /// accepts via the `/licenses/active` lookup.
    pub entitlement_app_keys: Vec<String>,
    /// `W2V_LICENSE_GATE_TOKEN_APP_KEYS` (default empty): app keys whose own
    /// active, live licence token entitles the caller on its own — no lookup.
    pub entitlement_token_app_keys: Vec<String>,
    /// `ASR_REQUEST_TIMEOUT_SECS`: server-side ceiling for one transcription
    /// (sync request and async job). Previously there was none, so a timed-out
    /// caller left whisper.cpp running. Default 480 s: below the 540 s Envoy
    /// /asr/ route timeout (480 + 60) and the 600 s strata transcribe caller.
    pub request_timeout_secs: u64,
    /// `GPU_LOCK_FILE`: shared mini2 GPU admission lock (e.g.
    /// `/tmp/mini2-gpu.lock`); unset disables the lock.
    pub gpu_lock_file: Option<String>,
    /// `GPU_LOCK_WAIT_SECS`: bounded wait for the shared GPU lock (default 60).
    pub gpu_lock_wait_secs: u64,
    /// `JOBS_DATABASE_URL`: this service's own Postgres database for async
    /// transcription jobs; unset disables the job surface.
    pub jobs_database_url: Option<String>,
    /// `ASYNC_JOBS_KINDS` (default `transcription`).
    pub jobs_kinds: Vec<String>,
    /// `JOBS_RETENTION_SECS` (default 3600).
    pub jobs_retention_secs: u64,
    /// `JOBS_TIMEOUT_ASR_SECS` (default `ASR_REQUEST_TIMEOUT_SECS`).
    pub jobs_timeout_secs: u64,
    /// GPU admission lane `transcribe` — `GPU_LANE_TRANSCRIBE_*` overrides of
    /// the w2v_common defaults (1 active / 8 waiting / 60 s). Malformed values
    /// fail boot.
    pub transcribe_lane: LaneConfig,
}

fn var(name: &str) -> Option<String> {
    env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// Comma-separated list env var (the w2v_common shape), falling back to the
/// default when empty, mirroring mlx-inference-server's licence gate.
fn list_env(name: &str, default: &[&str]) -> Vec<String> {
    let mut keys: Vec<String> = var(name)
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .map(str::to_owned)
        .collect();
    keys.dedup();
    if keys.is_empty() {
        keys = default.iter().map(|key| (*key).to_owned()).collect();
    }
    keys
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        // Port 8812-equivalent discipline from the w2v rules: never default to
        // a port that something else on the box owns. 9201 is the ASR port the
        // CoreDNS/ServiceEntry wiring already points at.
        let bind_addr = var("ASR_BIND_ADDR").unwrap_or_else(|| "0.0.0.0:9201".to_string());

        let model_path = var("ASR_MODEL_PATH")
            .or_else(|| var("ASR_MODEL"))
            .ok_or_else(|| {
                "ASR_MODEL_PATH is required: path to a whisper.cpp GGUF checkpoint \
                 (whisper.cpp cannot load the Python service's mlx-whisper repo id)"
                    .to_string()
            })?;

        let license_introspect_url = var("LICENSE_INTROSPECT_URL").unwrap_or_default();
        let auth_enabled = var("ENABLE_AUTH")
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(true);

        // The Python service refused to boot on this exact pair rather than
        // serving unauthenticated (asr_backend src/app.py). Keep that: an
        // auth-enabled ASR node that silently allows everything is a licence
        // bypass, and metering would attribute the work to nobody.
        if auth_enabled && license_introspect_url.is_empty() {
            return Err(
                "ENABLE_AUTH=true requires LICENSE_INTROSPECT_URL; refusing to boot \
                        rather than serve unauthenticated"
                    .to_string(),
            );
        }

        let request_timeout_secs = var("ASR_REQUEST_TIMEOUT_SECS")
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(480);
        let jobs_timeout_secs = var("JOBS_TIMEOUT_ASR_SECS")
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(request_timeout_secs);
        let jobs_retention_secs = var("JOBS_RETENTION_SECS")
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(3600);

        let transcribe_lane =
            LaneConfig::from_env(TRANSCRIBE_LANE, LaneConfig::transcribe_default())?;

        Ok(Self {
            bind_addr,
            model_path: PathBuf::from(model_path),
            n_threads: var("ASR_N_THREADS")
                .and_then(|v| v.parse().ok())
                .unwrap_or(4),
            max_audio_bytes: var("ASR_MAX_AUDIO_BYTES")
                .and_then(|v| v.parse().ok())
                .unwrap_or(100 * 1024 * 1024),
            auth_enabled,
            license_introspect_url,
            metering_redis_url: var("METERING_REDIS_URL"),
            service_name: var("ASR_SERVICE_NAME").unwrap_or_else(|| "asr-backend".to_string()),
            service_version: var("ASR_VERSION").unwrap_or_else(|| "0.1.0".to_string()),
            device: var("ASR_DEVICE").unwrap_or_else(|| "metal".to_string()),
            auth_delegating_subjects: var("AUTH_DELEGATING_SUBJECTS")
                .map(|v| {
                    v.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default(),
            entitlement_gate_enabled: var("W2V_LICENSE_GATE_ENABLED")
                .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                .unwrap_or(false),
            entitlement_app_keys: list_env("W2V_LICENSE_GATE_APP_KEYS", &["w2v"]),
            entitlement_token_app_keys: {
                let app_keys = list_env("W2V_LICENSE_GATE_APP_KEYS", &["w2v"]);
                list_env("W2V_LICENSE_GATE_TOKEN_APP_KEYS", &[])
                    .into_iter()
                    .filter(|key| app_keys.contains(key))
                    .collect()
            },
            w2v_licenses_url: var("W2V_LICENSES_URL"),
            request_timeout_secs,
            gpu_lock_file: var("GPU_LOCK_FILE"),
            gpu_lock_wait_secs: var("GPU_LOCK_WAIT_SECS")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(60),
            jobs_database_url: var("JOBS_DATABASE_URL"),
            jobs_kinds: var("ASYNC_JOBS_KINDS")
                .map(|v| crate::jobs::kinds_from(Some(&v)))
                .unwrap_or_else(|| crate::jobs::kinds_from(None)),
            jobs_retention_secs,
            jobs_timeout_secs,
            transcribe_lane,
        })
    }
}
