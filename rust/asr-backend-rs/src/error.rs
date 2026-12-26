//! Error envelope.
//!
//! The Python service answers every error with the shared w2v shape (see
//! `tests/test_error_envelope.py`):
//!
//! ```json
//! {"error": {"code": "...", "message": "...", "status": 401,
//!            "request_id": "<uuid7>", "timestamp": "YYYY-MM-DDTHH:MM:SSZ"}}
//! ```
//!
//! and sets the same id on the `X-Request-ID` response header. A caller that
//! logs that header today can quote it to support tomorrow; a `{"detail": ...}`
//! body (what this module used to emit) silently loses that.

use std::future::Future;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::json;

/// Request id on the response header, mirroring the Python middleware.
pub const REQUEST_ID_HEADER: &str = "x-request-id";
/// Response header carrying the wall time of the request in milliseconds.
pub const PROCESSING_TIME_HEADER: &str = "x-processing-time";

tokio::task_local! {
    /// The id the request-id middleware minted (or echoed) for the request in
    /// flight, so an error envelope carries the same id as the response header
    /// — the Python service pinned one id on `request.state` for both.
    static REQUEST_ID: String;
}

/// Run `future` with `id` as the current request id.
pub(crate) async fn with_request_id<F: Future>(id: String, future: F) -> F::Output {
    REQUEST_ID.scope(id, future).await
}

/// The current request id, when running inside [`with_request_id`].
pub(crate) fn current_request_id() -> Option<String> {
    REQUEST_ID.try_with(Clone::clone).ok()
}

#[derive(Debug, thiserror::Error)]
pub enum AppError {
    /// 400 — empty payload and other caller mistakes.
    #[error("{0}")]
    BadRequest(String),

    /// 401 — no credential was presented at all.
    #[error("Missing authentication token")]
    AuthenticationRequired,

    /// 401 — a credential was presented and it is not valid.
    #[error("{0}")]
    InvalidToken(String),

    /// 402 — the entitlement gate is armed and no accepted app licence is
    /// active for the tenant (`W2V_LICENSE_GATE_ENABLED`). `code` is
    /// `license_<state>` (e.g. `license_none`, `license_expired`).
    #[error("This tenant has no active Studio license.")]
    LicenceRefused { state: String, code: String },

    /// 503 — the entitlement gate could not establish entitlement (licences
    /// lookup unreachable, misconfigured base URL, indeterminate answer).
    /// Fail closed and retryable — never a statement about the tenant.
    #[error(
        "Could not verify this tenant's Studio license. This is not a statement \
         about your entitlement — retry shortly."
    )]
    LicenceUnavailable(String),

    /// 413 — the decoded audio payload is larger than `ASR_MAX_AUDIO_BYTES`
    /// (the multipart routes and `/v1/jobs` both answer this envelope; the
    /// router's body-size layer is only the coarse outer bound).
    #[error("{0}")]
    PayloadTooLarge(String),

    /// 404 — no such job, expired, or owned by another tenant.
    #[error("{0}")]
    NotFound(String),

    /// 503 — the GPU admission lane refused the request (`gpu_busy`), either
    /// because the queue is full or the wait past `max_wait_s` expired. The
    /// response body and `Retry-After` mirror `w2v_common.admission.handlers`.
    #[error("gpu lane {lane:?} busy; retry after {retry_after_s}s")]
    GpuBusy { lane: String, retry_after_s: u64 },

    /// 503 — model not loaded, shutting down, or licence service unreachable.
    #[error("{0}")]
    ServiceUnavailable(String),

    /// 503 — the async job surface is not configured on this host (`JOBS_DATABASE_URL`
    /// unset). Its own code lets a caller fall back to the synchronous route.
    #[error("Async jobs are not configured")]
    JobsNotConfigured,

    /// 429 — the async job queue is full, either for the caller's tenant
    /// (`JOBS_MAX_QUEUED_PER_TENANT`) or across tenants
    /// (`JOBS_MAX_QUEUED_GLOBAL`). Retry once the queue drains.
    #[error("async job queue is full ({scope})")]
    JobsQueueFull { scope: &'static str },

    /// 504 — the server-side transcription ceiling elapsed or the decode was
    /// cancelled (caller disconnect / job cancel).
    #[error("{0}")]
    GatewayTimeout(String),

    /// 500 — anything else.
    #[error("{0}")]
    Internal(String),
}

impl AppError {
    pub fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::AuthenticationRequired | Self::InvalidToken(_) => StatusCode::UNAUTHORIZED,
            Self::LicenceRefused { .. } => StatusCode::PAYMENT_REQUIRED,
            Self::PayloadTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::GpuBusy { .. } => StatusCode::SERVICE_UNAVAILABLE,
            Self::ServiceUnavailable(_) | Self::LicenceUnavailable(_) | Self::JobsNotConfigured => {
                StatusCode::SERVICE_UNAVAILABLE
            }
            Self::JobsQueueFull { .. } => StatusCode::TOO_MANY_REQUESTS,
            Self::GatewayTimeout(_) => StatusCode::GATEWAY_TIMEOUT,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// The machine-readable `error.code` the Python service emits.
    pub fn code(&self) -> &str {
        match self {
            Self::BadRequest(_) => "VALIDATION_ERROR",
            Self::AuthenticationRequired => "AUTHENTICATION_REQUIRED",
            Self::InvalidToken(_) => "INVALID_TOKEN",
            Self::LicenceRefused { code, .. } => code,
            Self::PayloadTooLarge(_) => "PAYLOAD_TOO_LARGE",
            Self::NotFound(_) => "NOT_FOUND",
            Self::GpuBusy { .. } => "gpu_busy",
            Self::ServiceUnavailable(_) => "SERVICE_UNAVAILABLE",
            Self::LicenceUnavailable(_) => "license_unavailable",
            Self::JobsNotConfigured => "jobs_not_configured",
            Self::JobsQueueFull { .. } => "jobs_queue_full",
            Self::GatewayTimeout(_) => "TIMEOUT",
            Self::Internal(_) => "INTERNAL_SERVER_ERROR",
        }
    }

    fn retry_after(&self) -> Option<u64> {
        match self {
            Self::GpuBusy { retry_after_s, .. } => Some(*retry_after_s),
            Self::ServiceUnavailable(_) | Self::LicenceUnavailable(_) => Some(30),
            Self::JobsQueueFull { .. } => Some(5),
            Self::JobsNotConfigured | Self::NotFound(_) | Self::PayloadTooLarge(_) => None,
            _ => None,
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        // The admission contract's body is NOT the error envelope: the Python
        // reference answers `{"error":"gpu_busy","lane":..,"retry_after":N}` and
        // callers key on that shape.
        if let Self::GpuBusy {
            lane,
            retry_after_s,
        } = &self
        {
            let body = json!({
                "error": "gpu_busy",
                "lane": lane,
                "retry_after": retry_after_s,
            });
            let mut resp = (StatusCode::SERVICE_UNAVAILABLE, axum::Json(body)).into_response();
            if let Ok(v) = HeaderValue::from_str(&retry_after_s.to_string()) {
                resp.headers_mut().insert(header::RETRY_AFTER, v);
            }
            return resp;
        }
        if let Self::LicenceUnavailable(reason) = &self {
            // The caller gets the generic retryable message; the operator log
            // keeps why the gate could not decide.
            tracing::warn!(reason = %reason, "entitlement gate could not establish entitlement");
        }
        let status = self.status();
        let request_id = current_request_id().unwrap_or_else(|| uuid::Uuid::now_v7().to_string());
        let body = json!({
            "error": {
                "code": self.code(),
                "message": self.to_string(),
                "status": status.as_u16(),
                "request_id": request_id,
                "timestamp": format_rfc3339_utc(SystemTime::now()),
            }
        });

        let mut resp = (status, axum::Json(body)).into_response();
        if let Ok(v) = HeaderValue::from_str(&request_id) {
            resp.headers_mut().insert(REQUEST_ID_HEADER, v);
        }
        if let Some(secs) = self.retry_after()
            && let Ok(v) = HeaderValue::from_str(&secs.to_string())
        {
            resp.headers_mut().insert(header::RETRY_AFTER, v);
        }
        resp
    }
}

/// `YYYY-MM-DDTHH:MM:SSZ` in UTC — the Python handler's `strftime` format.
///
/// Hand-rolled rather than pulling a date crate: the only consumer is this
/// envelope, the whole conversion is civil-from-days, and it is unit-tested
/// against fixed instants.
fn format_rfc3339_utc(at: SystemTime) -> String {
    let secs = at
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Howard Hinnant's `civil_from_days`, days since 1970-01-01.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_a_known_instant() {
        // 2026-11-13T22:11:38Z — the `timestamp` the live Python service
        // returned on a 401 during this port's parity probes.
        let at = UNIX_EPOCH + std::time::Duration::from_secs(1_794_607_898);
        assert_eq!(format_rfc3339_utc(at), "2026-11-13T22:11:38Z");
    }

    #[test]
    fn formats_the_epoch() {
        assert_eq!(format_rfc3339_utc(UNIX_EPOCH), "1970-01-01T00:00:00Z");
    }

    #[test]
    fn auth_errors_are_401_with_the_python_codes() {
        assert_eq!(AppError::AuthenticationRequired.status().as_u16(), 401);
        assert_eq!(
            AppError::AuthenticationRequired.code(),
            "AUTHENTICATION_REQUIRED"
        );
        assert_eq!(
            AppError::AuthenticationRequired.to_string(),
            "Missing authentication token"
        );
        assert_eq!(AppError::InvalidToken("bad".into()).code(), "INVALID_TOKEN");
    }

    #[test]
    fn a_503_tells_the_caller_to_retry() {
        assert_eq!(
            AppError::ServiceUnavailable("x".into()).retry_after(),
            Some(30)
        );
        assert_eq!(AppError::BadRequest("x".into()).retry_after(), None);
        assert_eq!(AppError::JobsNotConfigured.status().as_u16(), 503);
        assert_eq!(AppError::JobsNotConfigured.code(), "jobs_not_configured");
        assert_eq!(AppError::JobsNotConfigured.retry_after(), None);
    }

    #[test]
    fn gpu_busy_is_503_with_its_retry_after_and_404_is_not_found() {
        let busy = AppError::GpuBusy {
            lane: "transcribe".into(),
            retry_after_s: 7,
        };
        assert_eq!(busy.status().as_u16(), 503);
        assert_eq!(busy.code(), "gpu_busy");
        assert_eq!(busy.retry_after(), Some(7));
        let not_found = AppError::NotFound("no such job".into());
        assert_eq!(not_found.status().as_u16(), 404);
        assert_eq!(not_found.code(), "NOT_FOUND");
        assert_eq!(not_found.retry_after(), None);
        let too_large = AppError::PayloadTooLarge("too big".into());
        assert_eq!(too_large.status().as_u16(), 413);
        assert_eq!(too_large.code(), "PAYLOAD_TOO_LARGE");
    }

    #[test]
    fn a_full_job_queue_is_429_with_retry_after() {
        let full = AppError::JobsQueueFull { scope: "tenant" };
        assert_eq!(full.status().as_u16(), 429);
        assert_eq!(full.code(), "jobs_queue_full");
        assert_eq!(full.retry_after(), Some(5));
        assert!(full.to_string().contains("tenant"));
    }

    #[tokio::test]
    async fn an_error_envelope_takes_the_request_id_the_middleware_pinned() {
        let response = with_request_id("req-123".to_string(), async {
            AppError::BadRequest("bad".into()).into_response()
        })
        .await;
        assert_eq!(
            response.headers().get(REQUEST_ID_HEADER).unwrap(),
            "req-123"
        );
        let body = axum::body::to_bytes(response.into_body(), 1024 * 16)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["request_id"], "req-123");
    }
}
