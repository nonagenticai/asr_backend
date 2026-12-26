//! Cross-origin resource sharing and per-request response headers.
//!
//! The retired Python service mounted Starlette's CORSMiddleware from
//! `CORS_ORIGINS` (credentials allowed, any method/header, exposing
//! `X-Request-ID` and `X-Processing-Time`) and a RequestId middleware that
//! minted a uuid7 — or echoed the caller's `X-Request-ID` — on every response.
//! The edge ext-authz filter passes CORS preflight OPTIONS through to the
//! upstream ("which answers with the appropriate CORS headers"), so the
//! preflight must be answered here, before any handler or auth runs.
//!
//! Hand-rolled rather than pulling `tower-http`: the surface is a few header
//! lines and adding a crate would churn `Cargo.lock` for it.

use std::sync::Arc;
use std::time::Instant;

use axum::extract::{Request, State};
use axum::http::{HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::error::{self, PROCESSING_TIME_HEADER, REQUEST_ID_HEADER};

/// The origins the service answers CORS for (`CORS_ORIGINS`).
#[derive(Clone, Default)]
pub struct CorsConfig {
    pub origins: Arc<Vec<String>>,
}

impl CorsConfig {
    pub fn new(origins: Vec<String>) -> Self {
        Self {
            origins: Arc::new(origins),
        }
    }

    fn allows(&self, origin: &str) -> bool {
        self.origins.iter().any(|allowed| allowed == origin)
    }
}

fn is_preflight(req: &Request) -> bool {
    req.method() == Method::OPTIONS
        && req
            .headers()
            .contains_key(header::ACCESS_CONTROL_REQUEST_METHOD)
}

fn preflight_response(origin: &HeaderValue, requested_headers: Option<&str>) -> Response {
    let mut response = StatusCode::NO_CONTENT.into_response();
    let headers = response.headers_mut();
    headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin.clone());
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
        HeaderValue::from_static("true"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
    );
    // Starlette with allow_headers=["*"] mirrors the requested header list.
    let allow_headers = requested_headers
        .filter(|value| !value.trim().is_empty())
        .and_then(|value| HeaderValue::from_str(value).ok())
        .unwrap_or_else(|| HeaderValue::from_static("*"));
    headers.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, allow_headers);
    headers.insert(
        header::ACCESS_CONTROL_MAX_AGE,
        HeaderValue::from_static("600"),
    );
    headers.append(
        header::VARY,
        HeaderValue::from_static(
            "Origin, Access-Control-Request-Method, Access-Control-Request-Headers",
        ),
    );
    response
}

/// Answer CORS preflights and attach the CORS headers to every response for an
/// allowed origin. Runs outside the handlers, so a preflight never reaches the
/// licence gate.
pub(crate) async fn cors_middleware(
    State(config): State<CorsConfig>,
    req: Request,
    next: Next,
) -> Response {
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .filter(|value| {
            value
                .to_str()
                .map(|origin| config.allows(origin))
                .unwrap_or(false)
        })
        .cloned();
    let Some(origin) = origin else {
        // No Origin, or an origin not listed in CORS_ORIGINS: no CORS headers.
        // A disallowed preflight still gets an empty 204, which the browser
        // refuses because the allow-origin header is missing.
        if is_preflight(&req) {
            return StatusCode::NO_CONTENT.into_response();
        }
        return next.run(req).await;
    };

    if is_preflight(&req) {
        let requested_headers = req
            .headers()
            .get(header::ACCESS_CONTROL_REQUEST_HEADERS)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        return preflight_response(&origin, requested_headers.as_deref());
    }

    let mut response = next.run(req).await;
    let headers = response.headers_mut();
    headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
        HeaderValue::from_static("true"),
    );
    headers.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static("X-Request-ID, X-Processing-Time"),
    );
    headers.append(header::VARY, HeaderValue::from_static("Origin"));
    response
}

fn is_probe_path(path: &str) -> bool {
    path == "/health"
        || path.starts_with("/health/")
        || matches!(path, "/healthz" | "/ready" | "/readyz")
}

/// Mint (or echo the inbound) `X-Request-ID` for every response and stamp
/// `X-Processing-Time` on non-probe requests, as the Python RequestId and
/// RequestLogging middleware did. The id is pinned as a task-local so an error
/// envelope built inside the handler carries the same id as the header.
pub(crate) async fn request_id_middleware(req: Request, next: Next) -> Response {
    let path = req.uri().path().to_owned();
    let method = req.method().clone();
    let incoming = req
        .headers()
        .get(REQUEST_ID_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let request_id = incoming.unwrap_or_else(|| uuid::Uuid::now_v7().to_string());
    let started = Instant::now();

    let mut response = error::with_request_id(request_id.clone(), next.run(req)).await;

    if let Ok(value) = HeaderValue::from_str(&request_id) {
        response
            .headers_mut()
            .insert(HeaderName::from_static(REQUEST_ID_HEADER), value);
    }
    if !is_probe_path(&path) {
        let millis = started.elapsed().as_secs_f64() * 1000.0;
        if let Ok(value) = HeaderValue::from_str(&format!("{millis:.2}ms")) {
            response
                .headers_mut()
                .insert(HeaderName::from_static(PROCESSING_TIME_HEADER), value);
        }
        tracing::info!(
            request_id = %request_id,
            method = %method,
            path = %path,
            status = response.status().as_u16(),
            processing_ms = millis,
            "request completed"
        );
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::routing::{get, post};

    use crate::error::AppError;

    async fn spawn(origins: &[&str]) -> String {
        let config = CorsConfig::new(origins.iter().map(|o| (*o).to_owned()).collect());
        let app = Router::new()
            .route("/ok", post(|| async { "ok" }).get(|| async { "ok" }))
            .route(
                "/err",
                get(|| async { Err::<&'static str, AppError>(AppError::BadRequest("bad".into())) }),
            )
            .layer(axum::middleware::from_fn_with_state(
                config,
                cors_middleware,
            ))
            .layer(axum::middleware::from_fn(request_id_middleware));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn a_preflight_from_an_allowed_origin_is_answered_with_cors_headers() {
        let base = spawn(&["https://studio.example.com"]).await;
        let response = reqwest::Client::new()
            .request(reqwest::Method::OPTIONS, format!("{base}/ok"))
            .header("Origin", "https://studio.example.com")
            .header("Access-Control-Request-Method", "POST")
            .header(
                "Access-Control-Request-Headers",
                "authorization, content-type",
            )
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 204);
        let headers = response.headers();
        assert_eq!(
            headers.get("access-control-allow-origin").unwrap(),
            "https://studio.example.com"
        );
        assert_eq!(
            headers.get("access-control-allow-credentials").unwrap(),
            "true"
        );
        assert!(
            headers
                .get("access-control-allow-methods")
                .unwrap()
                .to_str()
                .unwrap()
                .contains("POST")
        );
        assert_eq!(
            headers.get("access-control-allow-headers").unwrap(),
            "authorization, content-type"
        );
        assert!(headers.get("x-request-id").unwrap().to_str().unwrap().len() >= 32);
    }

    #[tokio::test]
    async fn an_origin_not_in_cors_origins_gets_no_cors_headers() {
        let base = spawn(&["https://studio.example.com"]).await;
        let response = reqwest::Client::new()
            .request(reqwest::Method::OPTIONS, format!("{base}/ok"))
            .header("Origin", "https://evil.example.com")
            .header("Access-Control-Request-Method", "POST")
            .send()
            .await
            .unwrap();
        assert!(
            response
                .headers()
                .get("access-control-allow-origin")
                .is_none()
        );

        let actual = reqwest::Client::new()
            .post(format!("{base}/ok"))
            .header("Origin", "https://evil.example.com")
            .send()
            .await
            .unwrap();
        assert!(
            actual
                .headers()
                .get("access-control-allow-origin")
                .is_none()
        );
    }

    #[tokio::test]
    async fn an_actual_request_from_an_allowed_origin_carries_cors_and_request_headers() {
        let base = spawn(&["https://api.example.com"]).await;
        let response = reqwest::Client::new()
            .post(format!("{base}/ok"))
            .header("Origin", "https://api.example.com")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 200);
        let headers = response.headers();
        assert_eq!(
            headers.get("access-control-allow-origin").unwrap(),
            "https://api.example.com"
        );
        assert_eq!(
            headers.get("access-control-allow-credentials").unwrap(),
            "true"
        );
        assert_eq!(
            headers.get("access-control-expose-headers").unwrap(),
            "X-Request-ID, X-Processing-Time"
        );
        assert!(headers.get("x-request-id").is_some());
        assert!(headers.get("x-processing-time").is_some());
    }

    #[tokio::test]
    async fn the_inbound_request_id_is_echoed_and_an_error_envelope_reuses_it() {
        let base = spawn(&[]).await;
        let ok = reqwest::Client::new()
            .post(format!("{base}/ok"))
            .header("x-request-id", "client-supplied-id")
            .send()
            .await
            .unwrap();
        assert_eq!(
            ok.headers().get("x-request-id").unwrap(),
            "client-supplied-id"
        );

        let err = reqwest::Client::new()
            .get(format!("{base}/err"))
            .header("x-request-id", "client-supplied-id")
            .send()
            .await
            .unwrap();
        assert_eq!(err.status().as_u16(), 400);
        assert_eq!(
            err.headers().get("x-request-id").unwrap(),
            "client-supplied-id"
        );
        let body: serde_json::Value = err.json().await.unwrap();
        assert_eq!(body["error"]["request_id"], "client-supplied-id");
    }
}
