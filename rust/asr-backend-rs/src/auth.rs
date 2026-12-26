//! Identity and entitlement gate.
//!
//! Inbound auth on this service is **attribution for billing and a deny gate**:
//! the live Python service answers `401 AUTHENTICATION_REQUIRED` with no
//! credential and `401 INVALID_TOKEN` with a bad one (measured on mini2,
//! 2026-11-13), and w2v runs everything behind a licence token. The tenant is
//! resolved from `X-Tenant-Id: Bearer <licence-token>` (the estate's east-west
//! convention) or `Authorization: Bearer <token>`, onto the request, so a
//! metering event can name who spent the compute.
//!
//! ⚠️ An unauthenticated transcription is worse than a rejected one: it burns
//! GPU time that nobody is billed for. So a licence service that cannot be
//! reached is a 503 — never a free pass — and a token the service rejects is a
//! 401, never an anonymous request.
//!
//! The *entitlement* gate (`W2V_LICENSE_GATE_ENABLED`, the app-key/lookup
//! machinery of `w2v_common.auth.entitlement`, ported from
//! `mlx-inference-server/src/licence.rs`) is optional:
//! - **off** (default): identity resolution only, exactly as before;
//! - **on**: after identity, the active licence must also entitle the caller.
//!   A token that introspects active, whose app key is armed in
//!   `W2V_LICENSE_GATE_TOKEN_APP_KEYS`, whose record is live and whose tenant
//!   is the presented tenant entitles on its own. Otherwise
//!   `GET {W2V_LICENSES_URL}/licenses/active?tenant_id=&app_key=` decides per
//!   accepted app key (`W2V_LICENSE_GATE_APP_KEYS`). Verdicts: `active` /
//!   `expiring_soon` allow; `none` / `expired` / `revoked` are 402
//!   `license_<state>`; anything else — including "we could not ask" — is 503
//!   `license_unavailable` (fail closed, retryable), because telling an
//!   entitled customer they have no licence is worse than asking them to retry.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use axum::http::HeaderMap;
use serde::Deserialize;
use tokio::sync::Mutex;

use crate::error::AppError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identity {
    pub tenant_id: String,
    pub licence_id: Option<String>,
    /// Whose credential this is (introspected `subject_actor_sub` / `subject_id`),
    /// carried into metering attribution and the async-job row.
    pub subject_id: Option<String>,
}

/// A tenant must be a real, non-nil UUID before any GPU work starts: a slug or
/// sentinel passes every string cast and then billing silently skips the event
/// (the Python service's `require_tenant` 401s at the door for the same reason).
fn real_tenant(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    match uuid::Uuid::parse_str(trimmed) {
        Ok(id) if !id.is_nil() => Some(id.to_string()),
        _ => None,
    }
}

/// One licence record, as `POST /license/introspect` and
/// `GET /licenses/active` return it (same shape mlx-inference-server parses).
#[derive(Debug, Clone, Deserialize)]
struct LicenceRecord {
    #[serde(default)]
    active: bool,
    #[serde(default)]
    tenant_id: Option<String>,
    // The wire name is `license_id`, not the British spelling used everywhere
    // in this crate — a `licence_id` field here silently deserialises to None
    // and the metering event then carries no licence at all.
    #[serde(default, rename = "license_id")]
    licence_id: Option<String>,
    #[serde(default)]
    state: Option<String>,
    /// Whose credential this is. `subject_actor_sub` is the SA that presented
    /// the token; a delegating caller stamps the real tenant separately.
    #[serde(default)]
    subject_id: Option<String>,
    #[serde(default)]
    subject_actor_sub: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    starts_at: Option<String>,
    #[serde(default)]
    expires_at: Option<String>,
    #[serde(default)]
    revoked_at: Option<String>,
    #[serde(default)]
    app: Option<LicenceApp>,
    #[serde(default)]
    app_key: Option<String>,
    /// Why an inactive token is inactive (`invalid_token`, `token_not_found`,
    /// ...). The Python gate puts this after the colon in its 401 message, so a
    /// caller that greps for it sees no change.
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct LicenceApp {
    #[serde(default)]
    key: Option<String>,
}

impl LicenceRecord {
    /// The app key this record is for: `app.key`, else a flat `app_key`.
    fn app_key(&self) -> Option<&str> {
        self.app
            .as_ref()
            .and_then(|app| app.key.as_deref())
            .or(self.app_key.as_deref())
            .map(str::trim)
            .filter(|key| !key.is_empty())
    }

    /// Is the record's own window open? A record with no expiry is treated as
    /// live; `None` expiry = no end date.
    fn is_live(&self, now: i64) -> bool {
        if self.revoked_at.is_some() {
            return false;
        }
        if let Some(status) = self.status.as_deref()
            && matches!(status, "expired" | "revoked")
        {
            return false;
        }
        if let Some(starts_at) = self.starts_at.as_deref()
            && let Some(start) = parse_rfc3339(starts_at)
            && start > now
        {
            return false;
        }
        if let Some(expires_at) = self.expires_at.as_deref()
            && let Some(end) = parse_rfc3339(expires_at)
            && end <= now
        {
            return false;
        }
        true
    }
}

/// Entitlement policy, built by `main` when `W2V_LICENSE_GATE_ENABLED` is set.
#[derive(Debug, Clone)]
pub struct EntitlementPolicy {
    /// `W2V_LICENSE_GATE_APP_KEYS`: app keys the `/licenses/active` lookup asks about.
    pub app_keys: Vec<String>,
    /// `W2V_LICENSE_GATE_TOKEN_APP_KEYS`: app keys whose own active live token
    /// entitles on its own (no lookup).
    pub token_app_keys: Vec<String>,
    /// Licences service base URL (`W2V_LICENSES_URL` or derived from
    /// `LICENSE_INTROSPECT_URL`). Empty means the gate is armed with no URL:
    /// every entitlement check fails closed with 503 `license_unavailable`.
    pub active_url_base: String,
}

/// Statuses that positively entitle.
const ENTITLED_STATES: &[&str] = &["active", "expiring_soon"];

/// Statuses that are an authoritative refusal.
const LICENSE_BLOCKING_STATES: &[&str] = &["none", "expired", "revoked"];

/// The reason code the licences service puts on its own "no licence" 404.
const NO_ACTIVE_LICENSE_ERROR: &str = "no_active_license";

struct Cached {
    identity: Identity,
    /// The credential's own subject, kept so per-request delegation can be
    /// decided AFTER the cache: the effective tenant differs by header, so it
    /// must never be part of the cached value.
    subject: Option<String>,
    /// The introspected record, kept so the entitlement check can be applied to
    /// a cache hit (same 60 s window as the identity cache).
    record: LicenceRecord,
    expires_at: Instant,
}

pub struct LicenceGate {
    client: reqwest::Client,
    url: String,
    enabled: bool,
    /// 60 s positive cache — the same window w2v_common uses. Keyed by the
    /// presented token: an unkeyed cache would attribute tenant A's work to
    /// tenant B for up to a minute, which is a billing defect, not a
    /// performance tweak.
    cache: Mutex<HashMap<String, Cached>>,
    /// `AUTH_DELEGATING_SUBJECTS`: the service accounts allowed to stamp
    /// `X-Effective-Tenant-Id` on a request. Empty means nobody may.
    delegating_subjects: Vec<String>,
    /// `Some` when `W2V_LICENSE_GATE_ENABLED` is armed.
    entitlement: Option<EntitlementPolicy>,
}

const POSITIVE_TTL: Duration = Duration::from_secs(60);

/// Cache ceiling. The estate has a few dozen callers; anything beyond this is
/// churn, and dropping the map costs one introspect per caller to refill.
const CACHE_MAX: usize = 256;

impl LicenceGate {
    pub fn new(url: String, enabled: bool, delegating_subjects: Vec<String>) -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .expect("reqwest client"),
            url,
            enabled,
            cache: Mutex::new(HashMap::new()),
            delegating_subjects,
            entitlement: None,
        }
    }

    /// Arm the entitlement gate (`W2V_LICENSE_GATE_ENABLED=true`).
    pub fn with_entitlement(mut self, policy: EntitlementPolicy) -> Self {
        self.entitlement = Some(policy);
        self
    }

    /// Resolves the caller's identity (and, when armed, entitlement) from the
    /// request headers.
    pub async fn authenticate(&self, headers: &HeaderMap) -> Result<Identity, AppError> {
        if !self.enabled {
            return Ok(Identity {
                tenant_id: "unauthenticated".to_string(),
                licence_id: None,
                subject_id: None,
            });
        }

        let token = presented_token(headers).ok_or(AppError::AuthenticationRequired)?;

        let (identity, subject, record) = {
            let cached = {
                let cache = self.cache.lock().await;
                cache
                    .get(&token)
                    .filter(|c| c.expires_at > Instant::now())
                    .map(|c| (c.identity.clone(), c.subject.clone(), c.record.clone()))
            };
            match cached {
                Some(hit) => hit,
                None => {
                    let resolution = self.introspect(&token).await?;
                    let mut cache = self.cache.lock().await;
                    if cache.len() >= CACHE_MAX {
                        cache.clear();
                    }
                    cache.insert(
                        token.clone(),
                        Cached {
                            identity: resolution.0.clone(),
                            subject: resolution.1.clone(),
                            record: resolution.2.clone(),
                            expires_at: Instant::now() + POSITIVE_TTL,
                        },
                    );
                    resolution
                }
            }
        };

        if let Some(policy) = &self.entitlement {
            self.check_entitlement(policy, &record, &identity.tenant_id, &token)
                .await?;
        }

        effective_identity(
            headers,
            identity,
            subject.as_deref(),
            &self.delegating_subjects,
        )
    }

    /// The entitlement verdict for an authenticated licence token.
    async fn check_entitlement(
        &self,
        policy: &EntitlementPolicy,
        record: &LicenceRecord,
        tenant_id: &str,
        token: &str,
    ) -> Result<(), AppError> {
        if policy.active_url_base.is_empty() {
            // Armed without a licences URL is a fail-closed configuration: a
            // missing base URL must never turn the entitlement check off.
            return Err(AppError::LicenceUnavailable(
                "W2V_LICENSES_URL is not configured".into(),
            ));
        }
        let now = now_epoch();
        if self.self_entitling(policy, record, tenant_id, now) {
            return Ok(());
        }
        // The token does not prove entitlement on its own: ask the inventory,
        // once per accepted app key, and fold the answers.
        let mut verdicts = Vec::with_capacity(policy.app_keys.len());
        for app_key in &policy.app_keys {
            verdicts.push(self.lookup(policy, tenant_id, app_key, token).await?);
        }
        combine(&verdicts)
    }

    /// The token fast path (reference: `_introspected_license_verdict`).
    fn self_entitling(
        &self,
        policy: &EntitlementPolicy,
        record: &LicenceRecord,
        tenant_id: &str,
        now: i64,
    ) -> bool {
        if !record.active {
            return false;
        }
        let key_armed = record
            .app_key()
            .is_some_and(|key| policy.token_app_keys.iter().any(|armed| armed == key));
        key_armed && record.is_live(now) && record.tenant_id.as_deref() == Some(tenant_id)
    }

    /// `GET {base}/licenses/active?tenant_id=&app_key=`, using the caller's own
    /// licence token as the bearer (the licences service answers about the
    /// tenant that token belongs to — the exact question being asked). A 404 is
    /// a refusal ONLY when it carries the service's own discriminator;
    /// everything else indeterminate is a 503, never a 402.
    async fn lookup(
        &self,
        policy: &EntitlementPolicy,
        tenant_id: &str,
        app_key: &str,
        presented_token: &str,
    ) -> Result<LicenceRecord, AppError> {
        let url = format!(
            "{}/licenses/active?tenant_id={}&app_key={}",
            policy.active_url_base.trim_end_matches('/'),
            urlencode(tenant_id),
            urlencode(app_key)
        );
        let response = self
            .client
            .get(url)
            .bearer_auth(presented_token)
            .send()
            .await
            .map_err(|_| AppError::LicenceUnavailable("the licence lookup call failed".into()))?;

        match response.status().as_u16() {
            200 => response.json::<LicenceRecord>().await.map_err(|_| {
                AppError::LicenceUnavailable(
                    "the licence lookup answered a body we cannot read".into(),
                )
            }),
            // The licences service's own "no active licence" 404.
            404 => {
                let body = response.text().await.unwrap_or_default();
                let discriminator = serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|value| value.get("detail").cloned())
                    .and_then(|detail| detail.get("error").cloned())
                    .and_then(|error| error.as_str().map(str::to_owned));
                if discriminator.as_deref() == Some(NO_ACTIVE_LICENSE_ERROR) {
                    Ok(LicenceRecord {
                        active: false,
                        tenant_id: Some(tenant_id.to_owned()),
                        licence_id: None,
                        state: None,
                        subject_id: None,
                        subject_actor_sub: None,
                        status: Some("none".to_owned()),
                        starts_at: None,
                        expires_at: None,
                        revoked_at: None,
                        app: Some(LicenceApp {
                            key: Some(app_key.to_owned()),
                        }),
                        app_key: None,
                        reason: Some(NO_ACTIVE_LICENSE_ERROR.to_owned()),
                    })
                } else {
                    // A bare 404 is a misconfiguration, not a refusal.
                    Err(AppError::LicenceUnavailable(
                        "the licence lookup route is not the one we expect".into(),
                    ))
                }
            }
            // Several active licences is a data conflict the reference reads as
            // entitled with unknown expiry, and an authz rejection is a
            // misconfiguration that must not read as "no licence".
            409 => Ok(LicenceRecord {
                active: true,
                tenant_id: Some(tenant_id.to_owned()),
                licence_id: None,
                state: None,
                subject_id: None,
                subject_actor_sub: None,
                status: Some("active".to_owned()),
                starts_at: None,
                expires_at: None,
                revoked_at: None,
                app: Some(LicenceApp {
                    key: Some(app_key.to_owned()),
                }),
                app_key: None,
                reason: Some("ambiguous".to_owned()),
            }),
            _ => Err(AppError::LicenceUnavailable(
                "the licence lookup was refused or failed".into(),
            )),
        }
    }

    async fn introspect(
        &self,
        token: &str,
    ) -> Result<(Identity, Option<String>, LicenceRecord), AppError> {
        let resp = self
            .client
            .post(&self.url)
            // The token travels in the BODY (`{"token": ...}`), not in an
            // Authorization header: the endpoint is public and the token in
            // the body IS the credential (w2v_common middleware does exactly
            // this). Sending a bearer header answers 422.
            .json(&serde_json::json!({ "token": token }))
            .send()
            .await
            // A licence service we cannot reach is NOT a licence we may skip:
            // that is the one failure mode that turns a gate into a bypass.
            .map_err(|e| {
                AppError::ServiceUnavailable(format!("licence service unreachable: {e}"))
            })?;

        if resp.status() == reqwest::StatusCode::UNAUTHORIZED
            || resp.status() == reqwest::StatusCode::FORBIDDEN
        {
            let detail = introspect_error(resp).await;
            return Err(AppError::InvalidToken(format!(
                "Invalid or expired license token: {detail}"
            )));
        }
        if !resp.status().is_success() {
            return Err(AppError::ServiceUnavailable(format!(
                "licence introspection failed: HTTP {}",
                resp.status().as_u16()
            )));
        }

        let body: LicenceRecord = resp.json().await.map_err(|e| {
            AppError::ServiceUnavailable(format!("licence response unparseable: {e}"))
        })?;

        if !body.active {
            // A token the licences service does not recognise is a CREDENTIAL
            // problem, not an entitlement one: the live Python service answers
            // 401 INVALID_TOKEN here (measured 2026-11-13), and 402 is reserved
            // for the entitlement gate.
            let detail = body
                .reason
                .as_deref()
                .or(body.state.as_deref())
                .or(body.status.as_deref())
                .unwrap_or("invalid_token");
            return Err(AppError::InvalidToken(format!(
                "Invalid or expired license token: {detail}"
            )));
        }

        let tenant_id = body
            .tenant_id
            .as_deref()
            .and_then(real_tenant)
            .ok_or_else(|| {
                AppError::ServiceUnavailable("licence response had no valid tenant".into())
            })?;
        let subject = body.subject_actor_sub.clone().or(body.subject_id.clone());
        let identity = Identity {
            tenant_id,
            licence_id: body.licence_id.clone(),
            subject_id: subject.clone(),
        };

        Ok((identity, subject, body))
    }
}

/// Fold per-app-key verdicts (reference: `_combine_verdicts`).
fn combine(records: &[LicenceRecord]) -> Result<(), AppError> {
    for record in records {
        let state = state_of(record);
        if ENTITLED_STATES.contains(&state.as_str()) {
            return Ok(());
        }
    }
    for record in records {
        let state = state_of(record);
        if !LICENSE_BLOCKING_STATES.contains(&state.as_str()) {
            return Err(AppError::LicenceUnavailable(format!(
                "indeterminate licence state {state}"
            )));
        }
    }
    let state = records
        .first()
        .map(state_of)
        .unwrap_or_else(|| "unknown".to_owned());
    Err(refused(&state))
}

fn state_of(record: &LicenceRecord) -> String {
    if record.active {
        return record.status.clone().unwrap_or_else(|| "active".to_owned());
    }
    record
        .status
        .clone()
        .filter(|status| !status.trim().is_empty())
        // A record we synthesised for the service's own 404 carries `none`.
        .unwrap_or_else(|| "none".to_owned())
}

/// 402 — the tenant's licence is the problem, and retrying changes nothing.
fn refused(state: &str) -> AppError {
    AppError::LicenceRefused {
        state: state.to_owned(),
        code: format!("license_{state}"),
    }
}

/// RFC 3339 (`2026-11-13T18:00:00Z`, `...+01:00`, optional fractional seconds)
/// as seconds since the Unix epoch. Ported verbatim from mlx-inference-server's
/// licence gate so both services read the same licence windows the same way.
fn parse_rfc3339(value: &str) -> Option<i64> {
    let value = value.trim();
    let (date, rest) = value.split_once('T')?;
    let mut date_parts = date.split('-');
    let year: i64 = date_parts.next()?.parse().ok()?;
    let month: i64 = date_parts.next()?.parse().ok()?;
    let day: i64 = date_parts.next()?.parse().ok()?;
    if date_parts.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let (time, offset_seconds) = if let Some(time) = rest.strip_suffix('Z') {
        (time, 0i64)
    } else {
        let sign_at = rest.rfind(['+', '-'])?;
        let (time, zone) = rest.split_at(sign_at);
        let sign = if zone.starts_with('-') { -1 } else { 1 };
        let mut zone_parts = zone[1..].split(':');
        let hours: i64 = zone_parts.next()?.parse().ok()?;
        let minutes: i64 = zone_parts.next().unwrap_or("0").parse().ok()?;
        (time, sign * (hours * 3600 + minutes * 60))
    };
    let time = time.split('.').next()?;
    let mut time_parts = time.split(':');
    let hour: i64 = time_parts.next()?.parse().ok()?;
    let minute: i64 = time_parts.next()?.parse().ok()?;
    let second: i64 = time_parts.next().unwrap_or("0").parse().ok()?;
    let days = days_from_civil(year, month, day);
    Some(days * 86_400 + hour * 3600 + minute * 60 + second - offset_seconds)
}

/// Days since 1970-01-01 for a civil date (Howard Hinnant's algorithm).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let month_index = (month + 9) % 12;
    let day_of_year = (153 * month_index + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

fn now_epoch() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs() as i64)
        .unwrap_or_default()
}

/// Percent-encode one query/form value (RFC 3986 unreserved set kept as-is).
fn urlencode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// The `detail` the licences service gives for a rejected token, so the 401
/// message reads like the Python one (`... invalid_token`).
async fn introspect_error(resp: reqwest::Response) -> String {
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    serde_json::from_str::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| {
            v.get("detail")
                .and_then(|d| d.as_str().map(str::to_string))
                .or_else(|| {
                    v.get("error")
                        .and_then(|e| e.get("code"))
                        .and_then(|c| c.as_str())
                        .map(str::to_string)
                })
        })
        .unwrap_or_else(|| status.as_u16().to_string())
}

/// A service account may act *for* a tenant: `X-Effective-Tenant-Id` is
/// honoured ONLY when the credential's own subject is listed in
/// `AUTH_DELEGATING_SUBJECTS` — the same rule w2v_common applies, and the
/// reason an ASR cost event can name the run's tenant instead of the caller's
/// service-account tenant.
///
/// A customer subject is never on that list, so a tenant cannot mint an
/// effective-tenant header and spend as somebody else.
fn effective_identity(
    headers: &HeaderMap,
    mut identity: Identity,
    subject: Option<&str>,
    allow: &[String],
) -> Result<Identity, AppError> {
    let Some(subject) = subject else {
        return Ok(identity);
    };
    if !allow.iter().any(|s| s.eq_ignore_ascii_case(subject)) {
        return Ok(identity);
    }
    let Some(effective) = headers
        .get("x-effective-tenant-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|v| !v.is_empty())
    else {
        return Ok(identity);
    };
    identity.tenant_id = real_tenant(effective).ok_or_else(|| {
        AppError::BadRequest("X-Effective-Tenant-Id must be a non-nil tenant UUID".into())
    })?;
    Ok(identity)
}

/// The licence token on a request: `Authorization: Bearer <token>` first — the
/// platform/edge path, where the ingress forwards the caller's Keycloak JWT.
/// Else `X-Tenant-Id: Bearer <token>`, the estate's east-west convention (what
/// the w2v callers send) and the fallback. Mirrors `licence.rs` in
/// mlx_inference.
pub fn presented_token(headers: &HeaderMap) -> Option<String> {
    for name in ["authorization", "x-tenant-id"] {
        if let Some(raw) = headers.get(name).and_then(|v| v.to_str().ok()) {
            let token = raw
                .trim()
                .strip_prefix("Bearer ")
                .or_else(|| raw.trim().strip_prefix("bearer "))
                .unwrap_or(raw)
                .trim();
            if !token.is_empty() {
                return Some(token.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;
    use axum::routing::{get, post};
    use std::sync::Arc;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(*k, HeaderValue::from_str(v).unwrap());
        }
        h
    }

    #[test]
    fn authorization_wins_over_x_tenant_id() {
        let h = headers(&[
            ("x-tenant-id", "Bearer estate-token"),
            ("authorization", "Bearer keycloak-jwt"),
        ]);
        assert_eq!(presented_token(&h).as_deref(), Some("keycloak-jwt"));
    }

    #[test]
    fn x_tenant_id_is_the_fallback() {
        let h = headers(&[("x-tenant-id", "Bearer estate-token")]);
        assert_eq!(presented_token(&h).as_deref(), Some("estate-token"));
    }

    #[test]
    fn a_bare_token_is_accepted_without_the_bearer_prefix() {
        let h = headers(&[("x-tenant-id", "opaque")]);
        assert_eq!(presented_token(&h).as_deref(), Some("opaque"));
    }

    #[test]
    fn no_header_is_no_token() {
        assert_eq!(presented_token(&HeaderMap::new()), None);
        assert_eq!(presented_token(&headers(&[("x-tenant-id", "  ")])), None);
    }

    #[tokio::test]
    async fn a_disabled_gate_does_not_require_a_token() {
        let gate = LicenceGate::new(String::new(), false, Vec::new());
        let id = gate.authenticate(&HeaderMap::new()).await.unwrap();
        assert_eq!(id.tenant_id, "unauthenticated");
    }

    #[test]
    fn a_listed_service_account_may_act_for_another_tenant() {
        let allow = vec!["8382f0b3-c082-4f97-8d47-120ce5a18e05".to_string()];
        let sa_tenant = "3f2504e0-4f89-11d3-9a0c-0305e82c3301";
        let run_tenant = "0190c3a1-6a4e-7f0a-9c1d-2b3e4f5a6b7c";
        let base = Identity {
            tenant_id: sa_tenant.into(),
            licence_id: Some("lic".into()),
            subject_id: None,
        };
        let h = headers(&[("x-effective-tenant-id", run_tenant)]);
        let id = effective_identity(
            &h,
            base,
            Some("8382f0b3-c082-4f97-8d47-120ce5a18e05"),
            &allow,
        )
        .expect("valid delegated tenant");
        assert_eq!(id.tenant_id, run_tenant);
        // The licence is untouched — only the attribution moved.
        assert_eq!(id.licence_id.as_deref(), Some("lic"));

        // A malformed or nil delegated tenant is refused before any decode.
        let bad = headers(&[("x-effective-tenant-id", "not-a-uuid")]);
        let err = effective_identity(
            &bad,
            Identity {
                tenant_id: sa_tenant.into(),
                licence_id: None,
                subject_id: None,
            },
            Some("8382f0b3-c082-4f97-8d47-120ce5a18e05"),
            &allow,
        )
        .expect_err("malformed effective tenant");
        assert_eq!(err.status().as_u16(), 400);
        let nil = headers(&[(
            "x-effective-tenant-id",
            "00000000-0000-0000-0000-000000000000",
        )]);
        assert_eq!(
            effective_identity(
                &nil,
                Identity {
                    tenant_id: sa_tenant.into(),
                    licence_id: None,
                    subject_id: None,
                },
                Some("8382f0b3-c082-4f97-8d47-120ce5a18e05"),
                &allow,
            )
            .expect_err("nil tenant")
            .status()
            .as_u16(),
            400
        );
    }

    #[test]
    fn an_unlisted_subject_cannot_stamp_a_tenant() {
        let allow = vec!["8382f0b3-c082-4f97-8d47-120ce5a18e05".to_string()];
        let customer = "0190c3a1-6a4e-7f0a-9c1d-2b3e4f5a6b7c";
        let base = Identity {
            tenant_id: customer.into(),
            licence_id: None,
            subject_id: None,
        };
        let h = headers(&[(
            "x-effective-tenant-id",
            "0190c3a1-6a4e-7f0a-9c1d-2b3e4f5a6b7d",
        )]);
        let id = effective_identity(&h, base.clone(), Some("customer-subject"), &allow)
            .expect("unlisted subject keeps its own tenant");
        assert_eq!(id.tenant_id, customer);

        // No allowlist at all is the default and delegates to nobody.
        let id = effective_identity(&h, base, Some("8382f0b3-c082-4f97-8d47-120ce5a18e05"), &[])
            .expect("empty allowlist keeps its own tenant");
        assert_eq!(id.tenant_id, customer);
    }

    #[tokio::test]
    async fn an_armed_gate_answers_401_without_a_token() {
        let gate = LicenceGate::new("http://127.0.0.1:1/introspect".into(), true, Vec::new());
        let err = gate.authenticate(&HeaderMap::new()).await.unwrap_err();
        assert_eq!(err.code(), "AUTHENTICATION_REQUIRED");
        assert_eq!(err.status().as_u16(), 401);
    }

    #[tokio::test]
    async fn an_unreachable_licence_service_is_a_503_never_a_pass() {
        let gate = LicenceGate::new("http://127.0.0.1:1/introspect".into(), true, Vec::new());
        let err = gate
            .authenticate(&headers(&[("x-tenant-id", "Bearer t")]))
            .await
            .unwrap_err();
        assert_eq!(err.status().as_u16(), 503);
    }

    // ---- entitlement gate -------------------------------------------------

    /// Minimal licences-service mock: `/license/introspect` answers the JSON
    /// body chosen by the token (`speech-live`, `conveyor-live`,
    /// `marketing-live`, `speech-expired`), and `/licenses/active` answers
    /// `lookup_status`/`lookup_body`. Records lookup hits for assertions.
    #[derive(Clone)]
    struct MockState {
        lookup_status: u16,
        lookup_body: String,
        lookup_hits: Arc<Mutex<Vec<String>>>,
    }

    fn record_json(tenant: &str, app: &str, expires: &str) -> String {
        format!(
            r#"{{"active":true,"tenant_id":"{tenant}","license_id":"lic-{app}","status":"active","app":{{"key":"{app}"}},"expires_at":"{expires}"}}"#
        )
    }

    async fn spawn_mock(
        tenant: &str,
        lookup_status: u16,
        lookup_body: &str,
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        let hits = Arc::new(Mutex::new(Vec::new()));
        let state = MockState {
            lookup_status,
            lookup_body: lookup_body.to_string(),
            lookup_hits: hits.clone(),
        };
        let tenant_owned = tenant.to_string();
        let app = axum::Router::new()
            .route(
                "/license/introspect",
                post({
                    let tenant = tenant_owned.clone();
                    move |axum::Json(body): axum::Json<serde_json::Value>| {
                        let tenant = tenant.clone();
                        async move {
                            let token = body["token"].as_str().unwrap_or_default();
                            let payload = match token {
                                "speech-live" => {
                                    record_json(&tenant, "speech", "2999-01-01T00:00:00Z")
                                }
                                "conveyor-live" => {
                                    record_json(&tenant, "conveyor", "2999-01-01T00:00:00Z")
                                }
                                "marketing-live" => {
                                    record_json(&tenant, "marketing", "2999-01-01T00:00:00Z")
                                }
                                "speech-expired" => {
                                    record_json(&tenant, "speech", "2000-01-01T00:00:00Z")
                                }
                                _ => r#"{"active":false,"reason":"token_not_found"}"#.to_string(),
                            };
                            axum::Json(serde_json::from_str::<serde_json::Value>(&payload).unwrap())
                        }
                    }
                }),
            )
            .route(
                "/licenses/active",
                get({
                    let state = state.clone();
                    move |axum::extract::RawQuery(q): axum::extract::RawQuery| {
                        let state = state.clone();
                        async move {
                            state.lookup_hits.lock().await.push(q.unwrap_or_default());
                            let status = axum::http::StatusCode::from_u16(state.lookup_status)
                                .unwrap_or(axum::http::StatusCode::INTERNAL_SERVER_ERROR);
                            let body = axum::Json(
                                serde_json::from_str::<serde_json::Value>(&state.lookup_body)
                                    .unwrap_or(serde_json::json!({})),
                            );
                            (status, body)
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), hits)
    }

    fn policy(base: &str, app_keys: &[&str], token_app_keys: &[&str]) -> EntitlementPolicy {
        EntitlementPolicy {
            app_keys: app_keys.iter().map(|k| (*k).to_string()).collect(),
            token_app_keys: token_app_keys.iter().map(|k| (*k).to_string()).collect(),
            active_url_base: base.to_string(),
        }
    }

    const TENANT: &str = "3f2504e0-4f89-11d3-9a0c-0305e82c3301";

    #[tokio::test]
    async fn entitlement_off_admits_any_active_licence_app() {
        let (base, hits) = spawn_mock(TENANT, 404, "{}").await;
        let gate = LicenceGate::new(format!("{base}/license/introspect"), true, Vec::new());
        let id = gate
            .authenticate(&headers(&[("authorization", "Bearer marketing-live")]))
            .await
            .unwrap();
        assert_eq!(id.tenant_id, TENANT);
        assert!(
            hits.lock().await.is_empty(),
            "entitlement off must not look up"
        );
    }

    #[tokio::test]
    async fn an_armed_gate_admits_a_self_entitling_speech_licence() {
        let (base, hits) = spawn_mock(TENANT, 404, "{}").await;
        let gate = LicenceGate::new(format!("{base}/license/introspect"), true, Vec::new())
            .with_entitlement(policy(&base, &["speech", "w2v"], &["speech"]));
        let id = gate
            .authenticate(&headers(&[("authorization", "Bearer speech-live")]))
            .await
            .unwrap();
        assert_eq!(id.tenant_id, TENANT);
        assert!(
            hits.lock().await.is_empty(),
            "self-entitling token needs no lookup"
        );
    }

    #[tokio::test]
    async fn an_armed_gate_admits_a_self_entitling_conveyor_licence() {
        let (base, _hits) = spawn_mock(TENANT, 404, "{}").await;
        let gate = LicenceGate::new(format!("{base}/license/introspect"), true, Vec::new())
            .with_entitlement(policy(
                &base,
                &["speech", "w2v", "conveyor"],
                &["speech", "conveyor"],
            ));
        let id = gate
            .authenticate(&headers(&[("authorization", "Bearer conveyor-live")]))
            .await
            .unwrap();
        assert_eq!(id.tenant_id, TENANT);
    }

    #[tokio::test]
    async fn an_armed_gate_refuses_an_unaccepted_app_licence_with_402() {
        let (base, hits) =
            spawn_mock(TENANT, 404, r#"{"detail":{"error":"no_active_license"}}"#).await;
        let gate = LicenceGate::new(format!("{base}/license/introspect"), true, Vec::new())
            .with_entitlement(policy(&base, &["speech", "w2v"], &["speech"]));
        let err = gate
            .authenticate(&headers(&[("authorization", "Bearer marketing-live")]))
            .await
            .unwrap_err();
        assert_eq!(err.status().as_u16(), 402);
        assert_eq!(err.code(), "license_none");
        // One lookup per accepted app key.
        assert_eq!(hits.lock().await.len(), 2);
    }

    #[tokio::test]
    async fn an_expired_window_falls_through_to_the_lookup() {
        let body = record_json(TENANT, "speech", "2999-01-01T00:00:00Z");
        let (base, hits) = spawn_mock(TENANT, 200, &body).await;
        let gate = LicenceGate::new(format!("{base}/license/introspect"), true, Vec::new())
            .with_entitlement(policy(&base, &["speech"], &["speech"]));
        let id = gate
            .authenticate(&headers(&[("authorization", "Bearer speech-expired")]))
            .await
            .unwrap();
        assert_eq!(id.tenant_id, TENANT);
        assert_eq!(hits.lock().await.len(), 1);
    }

    #[tokio::test]
    async fn an_armed_gate_without_a_licences_url_fails_closed_with_503() {
        let (base, _hits) = spawn_mock(TENANT, 404, "{}").await;
        let gate = LicenceGate::new(format!("{base}/license/introspect"), true, Vec::new())
            .with_entitlement(policy("", &["speech"], &["speech"]));
        // Even a self-entitling app is denied when the gate has no base URL:
        // the armed gate must not silently turn into an open one.
        let err = gate
            .authenticate(&headers(&[("authorization", "Bearer conveyor-live")]))
            .await
            .unwrap_err();
        assert_eq!(err.status().as_u16(), 503);
        assert_eq!(err.code(), "license_unavailable");
    }

    #[tokio::test]
    async fn an_armed_entitlement_gate_answers_401_without_a_token() {
        let (base, _hits) = spawn_mock(TENANT, 404, "{}").await;
        let gate = LicenceGate::new(format!("{base}/license/introspect"), true, Vec::new())
            .with_entitlement(policy(&base, &["speech"], &["speech"]));
        let err = gate.authenticate(&HeaderMap::new()).await.unwrap_err();
        assert_eq!(err.status().as_u16(), 401);
        assert_eq!(err.code(), "AUTHENTICATION_REQUIRED");
    }

    #[tokio::test]
    async fn a_failed_lookup_is_503_license_unavailable() {
        let (base, _hits) = spawn_mock(TENANT, 500, "{}").await;
        let gate = LicenceGate::new(format!("{base}/license/introspect"), true, Vec::new())
            .with_entitlement(policy(&base, &["speech"], &["speech"]));
        let err = gate
            .authenticate(&headers(&[("authorization", "Bearer marketing-live")]))
            .await
            .unwrap_err();
        assert_eq!(err.status().as_u16(), 503);
        assert_eq!(err.code(), "license_unavailable");
    }

    #[tokio::test]
    async fn a_bare_lookup_404_is_503_not_a_refusal() {
        let (base, _hits) = spawn_mock(TENANT, 404, "{}").await;
        let gate = LicenceGate::new(format!("{base}/license/introspect"), true, Vec::new())
            .with_entitlement(policy(&base, &["speech"], &["speech"]));
        let err = gate
            .authenticate(&headers(&[("authorization", "Bearer marketing-live")]))
            .await
            .unwrap_err();
        assert_eq!(err.status().as_u16(), 503);
        assert_eq!(err.code(), "license_unavailable");
    }

    #[tokio::test]
    async fn an_ambiguous_lookup_409_entitles() {
        let (base, _hits) = spawn_mock(TENANT, 409, "{}").await;
        let gate = LicenceGate::new(format!("{base}/license/introspect"), true, Vec::new())
            .with_entitlement(policy(&base, &["speech"], &["speech"]));
        let id = gate
            .authenticate(&headers(&[("authorization", "Bearer marketing-live")]))
            .await
            .unwrap();
        assert_eq!(id.tenant_id, TENANT);
    }
}
