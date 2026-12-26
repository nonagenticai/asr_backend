//! Async transcription jobs: the same Postgres-backed contract the
//! `mlx-inference-server` hosts expose (`POST /v1/jobs`, `GET /v1/jobs/{id}`,
//! `DELETE /v1/jobs/{id}`), with this service's own kind and input.
//!
//! `POST /v1/jobs` body:
//! ```json
//! {"kind":"transcription","input":{
//!   "audio_base64":"...", "filename":"clip.mp3",
//!   "language":"en", "prompt":"...",
//!   "word_timestamps":true, "return_srt":false
//! }}
//! ```
//! Jobs run to completion under `JOBS_TIMEOUT_ASR_SECS` (default = the sync
//! `ASR_REQUEST_TIMEOUT_SECS`, 480 s) and store the HTTP answer, so
//! `GET /v1/jobs/{id}` result is `{status, content_type, body_base64}` where
//! the decoded body is the `/api/transcribe` JSON plus an OpenAI `usage` block.
//! A running job honours `DELETE` through a shared cancel flag that aborts the
//! whisper.cpp decode. Jobs live in this service's own database
//! (`JOBS_DATABASE_URL`); unset disables the job surface.
//!
//! Exactly one process runs the worker: it holds a Postgres session advisory
//! lock (`WORKER_LOCK_KEY`) for its lifetime before recovering orphaned
//! `running` rows or claiming anything. `licence_id` and `subject_id` are
//! stored at enqueue so an async job's cost event carries the same attribution
//! as the synchronous path (the worker has no request headers).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use sqlx::Row;
use sqlx::postgres::{PgPool, PgPoolOptions};

use crate::error::AppError;
use crate::routes::{AppState, transcribe_audio};
use crate::whisper::TranscribeOptions;

pub const KIND_TRANSCRIPTION: &str = "transcription";

const SCHEMA_SQL: &str = "\
CREATE TABLE IF NOT EXISTS async_job (
    id text PRIMARY KEY DEFAULT (gen_random_uuid()::text),
    kind text NOT NULL,
    status text NOT NULL CHECK (status IN ('queued','running','succeeded','failed','cancelled')),
    input text NOT NULL,
    result text,
    error text,
    tenant_id text NOT NULL,
    cancel_requested boolean NOT NULL DEFAULT false,
    created_at bigint NOT NULL,
    started_at bigint,
    finished_at bigint,
    expires_at bigint
);
CREATE INDEX IF NOT EXISTS async_job_claim_idx ON async_job (status, kind, created_at);
ALTER TABLE async_job ADD COLUMN IF NOT EXISTS licence_id text;
ALTER TABLE async_job ADD COLUMN IF NOT EXISTS subject_id text;
";

/// The right half of `pg_try_advisory_lock` for the single async-job worker.
const WORKER_LOCK_KEY: i64 = 0x6173_725f_776f_726b; // "asr_work"
/// Serialises the queue-cap check + insert (one transaction at a time), so two
/// concurrent submitters cannot both observe a free slot and overshoot a cap.
const ENQUEUE_LOCK_KEY: i64 = 0x0061_7372_5f65_6e71; // "asr_enq"

/// Outcome of an enqueue attempt: the new job id, or which cap refused it
/// (`"tenant"` / `"global"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnqueueResult {
    Enqueued(String),
    QueueFull(&'static str),
}
const MAX_ERROR_CHARS: usize = 2_000;
const CLEANUP_EVERY: Duration = Duration::from_secs(30);
/// Grace the outer job timer allows over the inner `ASR_REQUEST_TIMEOUT_SECS`
/// deadline, so the inner timeout (which sets the cancel flag and returns 504)
/// always wins and a job is never recorded as timed out while its decode is
/// still aborting.
const JOB_TIMEOUT_GRACE: Duration = Duration::from_secs(30);
/// How often the idle loop refreshes the job metrics from the database.
const METRICS_REFRESH: Duration = Duration::from_secs(5);

/// One kind's job state as `/metrics` renders it. Queue gauges come from a
/// database snapshot; the outcome counters count jobs THIS process finished.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct JobKindMetrics {
    pub queued: u64,
    pub running: u64,
    /// Age in seconds of the oldest `queued` row (0 when the queue is empty).
    pub oldest_queued_seconds: f64,
    pub succeeded_total: u64,
    pub failed_total: u64,
    pub cancelled_total: u64,
}

/// Async-job gauges and counters per kind, rendered by `GET /metrics`.
#[derive(Debug, Default)]
pub struct JobMetrics {
    kinds: Mutex<std::collections::BTreeMap<String, JobKindMetrics>>,
}

impl JobMetrics {
    fn lock(
        &self,
    ) -> std::sync::MutexGuard<'_, std::collections::BTreeMap<String, JobKindMetrics>> {
        self.kinds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Replace the queue gauges with one database snapshot, keeping the
    /// in-process outcome counters of every kind already seen.
    pub async fn refresh(&self, pool: &PgPool, kinds: &[String]) -> Result<(), sqlx::Error> {
        let now = now_secs();
        let rows = sqlx::query(
            "SELECT kind, status, count(*)::bigint AS n, min(created_at) AS oldest
               FROM async_job
              WHERE status IN ('queued', 'running')
              GROUP BY kind, status",
        )
        .fetch_all(pool)
        .await?;
        let mut fresh: std::collections::BTreeMap<String, JobKindMetrics> = kinds
            .iter()
            .map(|kind| (kind.clone(), JobKindMetrics::default()))
            .collect();
        for row in rows {
            let kind: String = row.try_get("kind")?;
            let status: String = row.try_get("status")?;
            let count: i64 = row.try_get("n")?;
            let oldest: Option<i64> = row.try_get("oldest")?;
            let entry = fresh.entry(kind).or_default();
            match status.as_str() {
                "queued" => {
                    entry.queued = count.max(0) as u64;
                    entry.oldest_queued_seconds =
                        oldest.map(|at| (now - at).max(0) as f64).unwrap_or(0.0);
                }
                "running" => entry.running = count.max(0) as u64,
                _ => {}
            }
        }
        let mut inner = self.lock();
        for (kind, entry) in fresh.iter_mut() {
            if let Some(prev) = inner.get(kind) {
                entry.succeeded_total = prev.succeeded_total;
                entry.failed_total = prev.failed_total;
                entry.cancelled_total = prev.cancelled_total;
            }
        }
        *inner = fresh;
        Ok(())
    }

    /// Count one finished job by the status the row was stored with.
    fn record_outcome(&self, kind: &str, stored_status: &str) {
        let mut inner = self.lock();
        let entry = inner.entry(kind.to_owned()).or_default();
        match stored_status {
            "succeeded" => entry.succeeded_total += 1,
            "cancelled" => entry.cancelled_total += 1,
            _ => entry.failed_total += 1,
        }
    }

    /// A copy of every kind's current values for the `/metrics` renderer.
    pub fn snapshot(&self) -> Vec<(String, JobKindMetrics)> {
        self.lock()
            .iter()
            .map(|(kind, m)| (kind.clone(), m.clone()))
            .collect()
    }
}

pub struct Jobs {
    pool: PgPool,
    kinds: Vec<String>,
    retention: Duration,
    timeout: Duration,
    /// `JOBS_MAX_QUEUED_PER_TENANT`: queued + running jobs one tenant may hold
    /// (0 disables the cap).
    max_queued_per_tenant: i64,
    /// `JOBS_MAX_QUEUED_GLOBAL`: queued jobs across tenants (0 disables).
    max_queued_global: i64,
    /// Cancel flags of the jobs this process is running right now.
    active: Mutex<HashMap<String, Arc<AtomicBool>>>,
    metrics: Arc<JobMetrics>,
}

#[derive(Debug, Clone)]
pub struct ClaimedJob {
    pub id: String,
    pub kind: String,
    pub input: String,
    pub tenant_id: String,
    pub licence_id: Option<String>,
    pub subject_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct JobView {
    pub id: String,
    pub kind: String,
    pub status: String,
    pub result: Option<String>,
    pub error: Option<String>,
    pub cancel_requested: bool,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
}

impl JobView {
    pub fn to_json(&self) -> Value {
        let result = self
            .result
            .as_deref()
            .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
            .unwrap_or(Value::Null);
        json!({
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "result": result,
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        })
    }
}

/// Parse `ASYNC_JOBS_KINDS`; defaults to `transcription`.
pub fn kinds_from(raw: Option<&str>) -> Vec<String> {
    let mut kinds: Vec<String> = raw
        .unwrap_or("transcription")
        .split(',')
        .map(|k| k.trim().to_ascii_lowercase())
        .filter(|k| k == KIND_TRANSCRIPTION)
        .collect();
    kinds.sort();
    kinds.dedup();
    kinds
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

impl Jobs {
    pub async fn connect(
        url: &str,
        kinds: Vec<String>,
        retention: Duration,
        timeout: Duration,
        max_queued_per_tenant: i64,
        max_queued_global: i64,
    ) -> Result<Self, String> {
        let pool = PgPoolOptions::new()
            .max_connections(6)
            .connect(url)
            .await
            .map_err(|e| format!("JOBS_DATABASE_URL connect failed: {e}"))?;
        sqlx::raw_sql(SCHEMA_SQL)
            .execute(&pool)
            .await
            .map_err(|e| format!("async_job schema failed: {e}"))?;
        Ok(Self {
            pool,
            kinds,
            retention,
            timeout,
            max_queued_per_tenant,
            max_queued_global,
            active: Mutex::new(HashMap::new()),
            metrics: Arc::new(JobMetrics::default()),
        })
    }

    pub fn kinds(&self) -> &[String] {
        &self.kinds
    }

    pub fn metrics(&self) -> &Arc<JobMetrics> {
        &self.metrics
    }

    /// Fail rows a previous process left `running`; queued rows stay claimable.
    /// Only the process that holds the worker advisory lock calls this, so a
    /// second replica can never mark a live worker's jobs failed.
    pub async fn recover(&self) -> Result<u64, sqlx::Error> {
        let now = now_secs();
        let expires = now + self.retention.as_secs() as i64;
        let res = sqlx::query(
            "UPDATE async_job
                SET status = 'failed',
                    error = COALESCE(error, 'host restarted before the job finished'),
                    finished_at = $1,
                    expires_at = $2
              WHERE status = 'running'",
        )
        .bind(now)
        .bind(expires)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected())
    }

    pub async fn cleanup(&self) -> Result<u64, sqlx::Error> {
        let now = now_secs();
        let stale_queued_before = now - self.retention.as_secs() as i64;
        let res = sqlx::query(
            "DELETE FROM async_job
              WHERE (expires_at IS NOT NULL AND expires_at < $1)
                 OR (status = 'queued' AND created_at < $2)",
        )
        .bind(now)
        .bind(stale_queued_before)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected())
    }

    /// Insert one queued job unless a queue cap refuses it. The cap check and
    /// the insert run in one transaction under `ENQUEUE_LOCK_KEY`, so the
    /// caps hold under concurrent submitters.
    ///
    /// - per tenant: rows in `queued` or `running` for `tenant_id`;
    /// - global: rows in `queued` across every tenant.
    pub async fn enqueue(
        &self,
        kind: &str,
        input: &str,
        tenant_id: &str,
        licence_id: Option<&str>,
        subject_id: Option<&str>,
    ) -> Result<EnqueueResult, sqlx::Error> {
        let mut tx = self.pool.begin().await?;
        sqlx::query("SELECT pg_advisory_xact_lock($1)")
            .bind(ENQUEUE_LOCK_KEY)
            .execute(&mut *tx)
            .await?;
        if self.max_queued_global > 0 {
            let queued: i64 =
                sqlx::query_scalar("SELECT count(*) FROM async_job WHERE status = 'queued'")
                    .fetch_one(&mut *tx)
                    .await?;
            if queued >= self.max_queued_global {
                tx.rollback().await?;
                return Ok(EnqueueResult::QueueFull("global"));
            }
        }
        if self.max_queued_per_tenant > 0 {
            let active: i64 = sqlx::query_scalar(
                "SELECT count(*) FROM async_job
                  WHERE tenant_id = $1 AND status IN ('queued', 'running')",
            )
            .bind(tenant_id)
            .fetch_one(&mut *tx)
            .await?;
            if active >= self.max_queued_per_tenant {
                tx.rollback().await?;
                return Ok(EnqueueResult::QueueFull("tenant"));
            }
        }
        let row = sqlx::query(
            "INSERT INTO async_job
                (kind, input, status, tenant_id, licence_id, subject_id, created_at)
             VALUES ($1, $2, 'queued', $3, $4, $5, $6)
             RETURNING id",
        )
        .bind(kind)
        .bind(input)
        .bind(tenant_id)
        .bind(licence_id)
        .bind(subject_id)
        .bind(now_secs())
        .fetch_one(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(EnqueueResult::Enqueued(row.try_get::<String, _>("id")?))
    }

    /// Read one job as `tenant_id` sees it: a row created by another tenant is
    /// indistinguishable from one that does not exist.
    pub async fn get(&self, id: &str, tenant_id: &str) -> Result<Option<JobView>, sqlx::Error> {
        let row = sqlx::query(
            "SELECT id, kind, status, result, error, cancel_requested,
                    created_at, started_at, finished_at
               FROM async_job
              WHERE id = $1 AND tenant_id = $2
                AND (expires_at IS NULL OR expires_at >= $3)",
        )
        .bind(id)
        .bind(tenant_id)
        .bind(now_secs())
        .fetch_optional(&self.pool)
        .await?;
        Ok(match row {
            Some(row) => Some(JobView {
                id: row.try_get("id")?,
                kind: row.try_get("kind")?,
                status: row.try_get("status")?,
                result: row.try_get("result")?,
                error: row.try_get("error")?,
                cancel_requested: row.try_get("cancel_requested")?,
                created_at: row.try_get("created_at")?,
                started_at: row.try_get("started_at")?,
                finished_at: row.try_get("finished_at")?,
            }),
            None => None,
        })
    }

    /// Cancel a queued job, or flag a running one for its worker to discard.
    /// Scoped to `tenant_id`: another tenant's job is untouched and reads as
    /// missing (`None`).
    pub async fn cancel(&self, id: &str, tenant_id: &str) -> Result<Option<JobView>, sqlx::Error> {
        let now = now_secs();
        let expires = now + self.retention.as_secs() as i64;
        sqlx::query(
            "UPDATE async_job
                SET status = 'cancelled', finished_at = $2, expires_at = $3
              WHERE id = $1 AND tenant_id = $4 AND status = 'queued'",
        )
        .bind(id)
        .bind(now)
        .bind(expires)
        .bind(tenant_id)
        .execute(&self.pool)
        .await?;
        let running = sqlx::query(
            "UPDATE async_job SET cancel_requested = true
              WHERE id = $1 AND tenant_id = $2 AND status = 'running'
             RETURNING id",
        )
        .bind(id)
        .bind(tenant_id)
        .fetch_optional(&self.pool)
        .await?;
        if running.is_some()
            && let Some(flag) = self.active.lock().ok().and_then(|m| m.get(id).cloned())
        {
            flag.store(true, Ordering::Relaxed);
        }
        self.get(id, tenant_id).await
    }

    pub async fn claim(&self) -> Result<Option<ClaimedJob>, sqlx::Error> {
        let row = sqlx::query(
            "UPDATE async_job
                SET status = 'running', started_at = $1
              WHERE id = (
                    SELECT id FROM async_job
                     WHERE status = 'queued' AND kind = ANY($2)
                     ORDER BY created_at
                     LIMIT 1
                     FOR UPDATE SKIP LOCKED
              )
             RETURNING id, kind, input, tenant_id, licence_id, subject_id",
        )
        .bind(now_secs())
        .bind(&self.kinds)
        .fetch_optional(&self.pool)
        .await?;
        Ok(match row {
            Some(row) => Some(ClaimedJob {
                id: row.try_get("id")?,
                kind: row.try_get("kind")?,
                input: row.try_get("input")?,
                tenant_id: row.try_get("tenant_id")?,
                licence_id: row.try_get("licence_id")?,
                subject_id: row.try_get("subject_id")?,
            }),
            None => None,
        })
    }

    pub async fn finish(
        &self,
        id: &str,
        status: &str,
        result: Option<&str>,
        error: Option<&str>,
    ) -> Result<Option<String>, sqlx::Error> {
        let now = now_secs();
        let expires = now + self.retention.as_secs() as i64;
        let row = sqlx::query(
            "UPDATE async_job
                SET status = CASE WHEN cancel_requested THEN 'cancelled' ELSE $2 END,
                    result = CASE WHEN cancel_requested THEN NULL ELSE $3 END,
                    error = CASE WHEN cancel_requested THEN 'cancelled by caller' ELSE $4 END,
                    finished_at = $5,
                    expires_at = $6
              WHERE id = $1 AND status = 'running'
             RETURNING status",
        )
        .bind(id)
        .bind(status)
        .bind(result)
        .bind(error)
        .bind(now)
        .bind(expires)
        .fetch_optional(&self.pool)
        .await?;
        Ok(match row {
            Some(row) => Some(row.try_get("status")?),
            None => None,
        })
    }

    /// Finish a job and count its stored outcome for `/metrics`.
    async fn record_finish(
        &self,
        job: &ClaimedJob,
        status: &str,
        result: Option<&str>,
        error: Option<&str>,
        context: &str,
    ) {
        match self.finish(&job.id, status, result, error).await {
            Ok(Some(stored)) => self.metrics.record_outcome(&job.kind, &stored),
            Ok(None) => {}
            Err(err) => tracing::error!(job = %job.id, error = %err, "{}", context),
        }
    }

    /// Run one claimed job under the job ceiling, store its outcome.
    ///
    /// The outer timer is the inner request ceiling + grace, so the inner
    /// `transcribe_audio` deadline decides timeouts (sets the cancel flag and
    /// returns 504). A job is counted and billed only after `finish()` stores
    /// `succeeded`: a late DELETE that flips the row to `cancelled` leaves no
    /// result and must not emit a cost event or a success metric.
    pub async fn run_claimed(self: &Arc<Self>, app: &Arc<AppState>, job: ClaimedJob) {
        let cancel = Arc::new(AtomicBool::new(false));
        if let Ok(mut active) = self.active.lock() {
            active.insert(job.id.clone(), Arc::clone(&cancel));
        }
        // Close the cancel window: a DELETE that landed between `claim()` and
        // the active-map insert set `cancel_requested` in the DB but found no
        // flag to set. Inserting first and then reading the row covers both
        // orderings (if the DELETE commits after the insert, its own active-map
        // lookup finds this flag).
        let cancelled_before_start =
            match sqlx::query("SELECT cancel_requested FROM async_job WHERE id = $1")
                .bind(&job.id)
                .fetch_optional(&self.pool)
                .await
            {
                Ok(Some(row)) => row.try_get::<bool, _>("cancel_requested").unwrap_or(false),
                Ok(None) => false,
                Err(err) => {
                    tracing::warn!(job = %job.id, error = %err, "reading cancel_requested failed");
                    false
                }
            };
        if cancelled_before_start {
            cancel.store(true, Ordering::Relaxed);
        }

        let outcome = if cancelled_before_start {
            Ok(Err(AppError::GatewayTimeout("cancelled by caller".into())))
        } else {
            tokio::time::timeout(
                self.timeout + JOB_TIMEOUT_GRACE,
                execute(app, &job, Arc::clone(&cancel)),
            )
            .await
        };
        if let Ok(mut active) = self.active.lock() {
            active.remove(&job.id);
        }

        let identity = crate::auth::Identity {
            tenant_id: job.tenant_id.clone(),
            licence_id: job.licence_id.clone(),
            subject_id: job.subject_id.clone(),
        };

        match outcome {
            Err(_) => {
                cancel.store(true, Ordering::Relaxed);
                app.metrics.record_timeout();
                let message = format!("job_timeout: did not finish within {:?}", self.timeout);
                tracing::warn!(job = %job.id, "{message}");
                self.record_finish(
                    &job,
                    "failed",
                    None,
                    Some(&message),
                    "recording job timeout failed",
                )
                .await;
            }
            Ok(Err(err)) => {
                crate::routes::record_failure(&app.metrics, &err);
                let message: String = err.to_string().chars().take(MAX_ERROR_CHARS).collect();
                self.record_finish(
                    &job,
                    "failed",
                    None,
                    Some(&message),
                    "recording job failure failed",
                )
                .await;
            }
            Ok(Ok(executed)) => {
                let result = json!({
                    "status": 200,
                    "content_type": "application/json",
                    "body_base64": STANDARD.encode(&executed.body),
                })
                .to_string();
                match self.finish(&job.id, "succeeded", Some(&result), None).await {
                    Ok(Some(stored)) => {
                        self.metrics.record_outcome(&job.kind, &stored);
                        if stored == "succeeded" {
                            crate::routes::record_success(
                                app,
                                &identity,
                                executed.duration,
                                executed.language.as_deref(),
                                executed.segments,
                                executed.latency_ms,
                            );
                        } else {
                            tracing::info!(
                                job = %job.id,
                                status = %stored,
                                "async job cancelled before its result was stored; not billed"
                            );
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::error!(job = %job.id, error = %err, "recording job success failed")
                    }
                }
            }
        }
    }
}

/// A transcription job's JSON input.
#[derive(Debug, serde::Deserialize)]
struct TranscriptionInput {
    audio_base64: String,
    #[serde(default)]
    filename: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    word_timestamps: Option<bool>,
    #[serde(default)]
    return_srt: Option<bool>,
}

struct Executed {
    body: Vec<u8>,
    duration: f64,
    language: Option<String>,
    segments: usize,
    latency_ms: u64,
}

async fn execute(
    app: &Arc<AppState>,
    job: &ClaimedJob,
    cancel: Arc<AtomicBool>,
) -> Result<Executed, AppError> {
    let started = std::time::Instant::now();
    if job.kind != KIND_TRANSCRIPTION {
        return Err(AppError::BadRequest(format!(
            "unsupported job kind: {}",
            job.kind
        )));
    }
    let input: TranscriptionInput = serde_json::from_str(&job.input)
        .map_err(|e| AppError::BadRequest(format!("invalid transcription job input: {e}")))?;
    let raw = STANDARD
        .decode(input.audio_base64.trim())
        .map_err(|e| AppError::BadRequest(format!("audio_base64 is not valid base64: {e}")))?;
    if raw.is_empty() {
        return Err(AppError::BadRequest("Empty audio payload".into()));
    }
    if raw.len() > app.config.max_audio_bytes {
        return Err(AppError::PayloadTooLarge(format!(
            "audio payload exceeds ASR_MAX_AUDIO_BYTES ({} bytes)",
            app.config.max_audio_bytes
        )));
    }
    let ext = input
        .filename
        .as_deref()
        .and_then(|f| std::path::Path::new(f).extension())
        .and_then(|e| e.to_str())
        .map(str::to_string);
    let opts = TranscribeOptions {
        language: app.config.resolve_language(input.language),
        word_timestamps: input.word_timestamps.unwrap_or(true),
        prompt: input.prompt,
    };
    let result = transcribe_audio(app, raw, ext, opts, Some(cancel)).await?;
    let latency_ms = started.elapsed().as_millis() as u64;
    let duration = result.duration;
    let language = result.language.clone();
    let segments = result.segments.len();
    let srt = input
        .return_srt
        .unwrap_or(false)
        .then(|| crate::srt::to_srt(&result.segments));
    let mut value = serde_json::to_value(crate::models::TranscriptionResponse {
        backend: "whisper-rs".to_string(),
        model: app.engine.model_name.clone(),
        language: result.language,
        duration: result.duration,
        text: result.text,
        segments: result.segments,
        srt,
    })
    .map_err(|e| AppError::Internal(format!("encoding the transcript failed: {e}")))?;
    value["usage"] = json!({"type": "duration", "seconds": duration});
    let body = serde_json::to_vec(&value)
        .map_err(|e| AppError::Internal(format!("encoding the transcript failed: {e}")))?;
    Ok(Executed {
        body,
        duration,
        language,
        segments,
        latency_ms,
    })
}

/// Start the job worker. A no-op when jobs are not configured.
///
/// Two independent tasks: the worker (single instance, guarded by a Postgres
/// session advisory lock for its lifetime, recovering orphaned rows at start
/// and cleaning expired rows on a timer regardless of queue load) and the
/// metrics refresher (a blocked decode can no longer freeze the queue gauges).
pub fn start(app: Arc<AppState>) {
    let Some(jobs) = app.jobs.clone() else {
        return;
    };

    {
        let jobs = Arc::clone(&jobs);
        tokio::spawn(async move {
            loop {
                if let Err(err) = jobs.metrics.refresh(&jobs.pool, &jobs.kinds).await {
                    tracing::warn!(error = %err, "async job metrics refresh failed");
                }
                tokio::time::sleep(METRICS_REFRESH).await;
            }
        });
    }

    tokio::spawn(async move {
        // Hold one dedicated connection for the session advisory lock. If a
        // second process (rolling deploy, stray start) shares the database it
        // stands by and never touches running rows.
        let mut lock_conn = match jobs.pool.acquire().await {
            Ok(conn) => conn,
            Err(err) => {
                tracing::error!(error = %err, "async job worker: lock connection failed");
                return;
            }
        };
        loop {
            let acquired: Result<bool, sqlx::Error> =
                sqlx::query_scalar("SELECT pg_try_advisory_lock($1)")
                    .bind(WORKER_LOCK_KEY)
                    .fetch_one(&mut *lock_conn)
                    .await;
            match acquired {
                Ok(true) => break,
                Ok(false) => {
                    tracing::warn!("another async job worker holds the advisory lock; standing by");
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
                Err(err) => {
                    tracing::error!(error = %err, "async job worker: lock check failed");
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
            }
        }

        if let Err(err) = jobs.recover().await {
            tracing::error!(error = %err, "async job recovery failed");
        }
        let mut last_cleanup: Option<std::time::Instant> = None;
        loop {
            if last_cleanup
                .map(|at: std::time::Instant| at.elapsed() >= CLEANUP_EVERY)
                .unwrap_or(true)
            {
                last_cleanup = Some(std::time::Instant::now());
                if let Err(err) = jobs.cleanup().await {
                    tracing::warn!(error = %err, "async job cleanup failed");
                }
            }
            match jobs.claim().await {
                Ok(Some(job)) => jobs.run_claimed(&app, job).await,
                Ok(None) => tokio::time::sleep(Duration::from_millis(500)).await,
                Err(err) => {
                    tracing::warn!(error = %err, "async job claim failed");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        }
        // `lock_conn` is intentionally held until this task ends.
    });
}

/// Validate a transcription job's `input` at enqueue time so a malformed or
/// oversized payload is refused before it is stored in Postgres (the worker
/// re-validates when it executes a row). Same error shapes as `execute`.
pub(crate) fn validate_transcription_input(
    input: &Value,
    max_audio_bytes: usize,
) -> Result<(), AppError> {
    let encoded = input
        .get("audio_base64")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            AppError::BadRequest("audio_base64 is required and must be a string".into())
        })?
        .trim();
    if encoded.is_empty() {
        return Err(AppError::BadRequest("Empty audio payload".into()));
    }
    // Reject an oversize payload BEFORE allocating the decoded bytes: base64
    // expands 3 bytes into 4 characters, so len/4*3 is an upper bound.
    let upper_bound = encoded.len() / 4 * 3;
    if upper_bound > max_audio_bytes.saturating_add(3) {
        return Err(AppError::PayloadTooLarge(format!(
            "audio payload exceeds ASR_MAX_AUDIO_BYTES ({max_audio_bytes} bytes)"
        )));
    }
    let decoded_len = STANDARD
        .decode(encoded)
        .map_err(|e| AppError::BadRequest(format!("audio_base64 is not valid base64: {e}")))?
        .len();
    if decoded_len == 0 {
        return Err(AppError::BadRequest("Empty audio payload".into()));
    }
    if decoded_len > max_audio_bytes {
        return Err(AppError::PayloadTooLarge(format!(
            "audio payload exceeds ASR_MAX_AUDIO_BYTES ({max_audio_bytes} bytes)"
        )));
    }
    Ok(())
}

/// `POST /v1/jobs` — authenticated with the same identity gate as
/// transcription; the tenant is stored with the job for attribution and
/// scopes every later read or cancel.
///
/// The body is read only AFTER authentication (a `Json` extractor would
/// buffer/parse it first, letting an unauthenticated caller allocate the
/// body limit before getting a 401).
pub async fn create(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    request: axum::extract::Request,
) -> Result<Response, AppError> {
    let identity = st.gate.authenticate(&headers).await?;
    let Some(jobs) = st.jobs.clone() else {
        return Ok(AppError::JobsNotConfigured.into_response());
    };
    let limit = st
        .config
        .max_audio_bytes
        .saturating_mul(4)
        .saturating_div(3)
        .saturating_add(1024 * 1024);
    let bytes = axum::body::to_bytes(request.into_body(), limit)
        .await
        .map_err(|e| {
            let message = e.to_string();
            if message.contains("length limit") {
                AppError::PayloadTooLarge("job body exceeds the size limit".into())
            } else {
                AppError::BadRequest(format!("could not read the job body: {message}"))
            }
        })?;
    let request: Value = serde_json::from_slice(&bytes)
        .map_err(|e| AppError::BadRequest(format!("invalid JSON body: {e}")))?;
    let kind = request
        .get("kind")
        .and_then(Value::as_str)
        .map(|k| k.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if !jobs.kinds().iter().any(|k| k == &kind) {
        return Err(AppError::BadRequest(format!(
            "kind must be one of this host's async job kinds: {}",
            jobs.kinds().join(", ")
        )));
    }
    let input = request
        .get("input")
        .cloned()
        .ok_or_else(|| AppError::BadRequest("input is required".into()))?;
    if kind == KIND_TRANSCRIPTION {
        validate_transcription_input(&input, st.config.max_audio_bytes)?;
    }
    let input_json = serde_json::to_string(&input).unwrap_or_else(|_| "null".to_owned());
    match jobs
        .enqueue(
            &kind,
            &input_json,
            &identity.tenant_id,
            identity.licence_id.as_deref(),
            identity.subject_id.as_deref(),
        )
        .await
    {
        Ok(EnqueueResult::Enqueued(id)) => Ok((
            StatusCode::ACCEPTED,
            axum::Json(json!({ "id": id, "kind": kind, "status": "queued" })),
        )
            .into_response()),
        Ok(EnqueueResult::QueueFull(scope)) => {
            tracing::warn!(
                tenant_id = %identity.tenant_id,
                scope = %scope,
                "async job queue full; refusing submission"
            );
            Err(AppError::JobsQueueFull { scope })
        }
        Err(err) => {
            tracing::error!(error = %err, "enqueueing async job failed");
            Err(AppError::Internal("the job could not be queued".into()))
        }
    }
}

/// `GET /v1/jobs/{id}` — scoped to the authenticated caller's tenant.
pub async fn get(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, AppError> {
    let identity = st.gate.authenticate(&headers).await?;
    let Some(jobs) = st.jobs.clone() else {
        return Ok(AppError::JobsNotConfigured.into_response());
    };
    match jobs.get(&id, &identity.tenant_id).await {
        Ok(Some(view)) => Ok(axum::Json(view.to_json()).into_response()),
        Ok(None) => Err(AppError::NotFound("no such job, or it has expired".into())),
        Err(err) => {
            tracing::error!(error = %err, "reading async job failed");
            Err(AppError::Internal("the job could not be read".into()))
        }
    }
}

/// `DELETE /v1/jobs/{id}` — cancel a queued job or abort a running decode;
/// scoped to the authenticated caller's tenant.
pub async fn cancel(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, AppError> {
    let identity = st.gate.authenticate(&headers).await?;
    let Some(jobs) = st.jobs.clone() else {
        return Ok(AppError::JobsNotConfigured.into_response());
    };
    match jobs.cancel(&id, &identity.tenant_id).await {
        Ok(Some(view)) => Ok(axum::Json(view.to_json()).into_response()),
        Ok(None) => Err(AppError::NotFound("no such job, or it has expired".into())),
        Err(err) => {
            tracing::error!(error = %err, "cancelling async job failed");
            Err(AppError::Internal("the job could not be cancelled".into()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_default_to_transcription_and_reject_unknown() {
        assert_eq!(kinds_from(None), vec!["transcription".to_string()]);
        assert_eq!(
            kinds_from(Some(" transcription, ocr ")),
            vec!["transcription".to_string()]
        );
        assert!(kinds_from(Some("ocr")).is_empty());
    }

    /// DB-backed fixture: `JOBS_TEST_DATABASE_URL` names the Postgres the
    /// scoping test runs against. In CI it is required (a missing URL must
    /// not read as a green skip); a bare local run without a database skips
    /// and says so.
    /// Serialize the DB-backed tests. `Jobs::connect` runs `CREATE TABLE IF NOT
    /// EXISTS async_job` / `ALTER TABLE` on first connect; two tests connecting
    /// concurrently race inside Postgres's `pg_type` catalog (duplicate key on
    /// `pg_type_typname_nsp_index`, measured on CI 2026-12-25).
    static TEST_DB_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    async fn test_jobs_with(
        max_queued_per_tenant: i64,
        max_queued_global: i64,
    ) -> Option<(tokio::sync::MutexGuard<'static, ()>, Jobs)> {
        let guard = TEST_DB_LOCK.lock().await;
        let url = match std::env::var("JOBS_TEST_DATABASE_URL") {
            Ok(url) if !url.trim().is_empty() => url,
            _ => {
                assert!(
                    std::env::var_os("CI").is_none(),
                    "JOBS_TEST_DATABASE_URL must be set in CI (the jobs tests need Postgres)"
                );
                eprintln!("skipping DB-backed jobs test: JOBS_TEST_DATABASE_URL is unset");
                return None;
            }
        };
        let jobs = Jobs::connect(
            &url,
            kinds_from(None),
            Duration::from_secs(3600),
            Duration::from_secs(480),
            max_queued_per_tenant,
            max_queued_global,
        )
        .await
        .unwrap_or_else(|err| panic!("connect the test database: {err}"));
        Some((guard, jobs))
    }

    async fn test_jobs() -> Option<(tokio::sync::MutexGuard<'static, ()>, Jobs)> {
        test_jobs_with(16, 64).await
    }

    async fn enqueue_id(jobs: &Jobs, tenant: &str) -> String {
        match jobs
            .enqueue(
                KIND_TRANSCRIPTION,
                r#"{"audio_base64":"AA=="}"#,
                tenant,
                None,
                None,
            )
            .await
            .expect("enqueue")
        {
            EnqueueResult::Enqueued(id) => id,
            EnqueueResult::QueueFull(scope) => panic!("unexpected queue full ({scope})"),
        }
    }

    #[test]
    fn enqueue_validation_refuses_missing_empty_malformed_and_oversized_audio() {
        let max = 16;
        let ok = json!({"audio_base64": STANDARD.encode([0u8; 16])});
        assert!(validate_transcription_input(&ok, max).is_ok());

        for (input, expected_status) in [
            (json!({}), 400u16),
            (json!({"audio_base64": 5}), 400),
            (json!({"audio_base64": ""}), 400),
            (json!({"audio_base64": "not base64!!"}), 400),
            (json!({"audio_base64": STANDARD.encode([0u8; 17])}), 413),
        ] {
            let err = validate_transcription_input(&input, max)
                .expect_err(&format!("{input} must be refused at enqueue"));
            assert_eq!(err.status().as_u16(), expected_status, "input {input}");
        }
    }

    #[tokio::test]
    async fn the_per_tenant_cap_refuses_the_next_job_and_another_tenant_still_enqueues() {
        let Some((_db_lock, jobs)) = test_jobs_with(2, 1000).await else {
            return;
        };
        let (a, b) = ("cap-tenant-a", "cap-tenant-b");
        sqlx::query("DELETE FROM async_job WHERE tenant_id IN ($1, $2)")
            .bind(a)
            .bind(b)
            .execute(&jobs.pool)
            .await
            .expect("clean the test rows");
        let first = enqueue_id(&jobs, a).await;
        let _second = enqueue_id(&jobs, a).await;
        assert_eq!(
            jobs.enqueue(
                KIND_TRANSCRIPTION,
                r#"{"audio_base64":"AA=="}"#,
                a,
                None,
                None
            )
            .await
            .expect("enqueue"),
            EnqueueResult::QueueFull("tenant"),
            "the third active job for tenant A is refused"
        );
        let _other = enqueue_id(&jobs, b).await; // another tenant's bucket is separate
        let cancelled = jobs.cancel(&first, a).await.expect("cancel").expect("row");
        assert_eq!(cancelled.status, "cancelled");
        let _third = enqueue_id(&jobs, a).await; // the cancel freed the slot
        sqlx::query("DELETE FROM async_job WHERE tenant_id IN ($1, $2)")
            .bind(a)
            .bind(b)
            .execute(&jobs.pool)
            .await
            .expect("clean the test rows");
    }

    #[tokio::test]
    async fn the_global_cap_counts_queued_jobs_across_tenants() {
        let Some((_db_lock, mut jobs)) = test_jobs_with(1000, 0).await else {
            return;
        };
        let (a, b) = ("cap-global-a", "cap-global-b");
        sqlx::query("DELETE FROM async_job WHERE tenant_id IN ($1, $2)")
            .bind(a)
            .bind(b)
            .execute(&jobs.pool)
            .await
            .expect("clean the test rows");
        let existing: i64 =
            sqlx::query_scalar("SELECT count(*) FROM async_job WHERE status = 'queued'")
                .fetch_one(&jobs.pool)
                .await
                .expect("count queued rows");
        jobs.max_queued_global = existing + 1;
        let first = enqueue_id(&jobs, a).await;
        assert_eq!(
            jobs.enqueue(
                KIND_TRANSCRIPTION,
                r#"{"audio_base64":"AA=="}"#,
                b,
                None,
                None
            )
            .await
            .expect("enqueue"),
            EnqueueResult::QueueFull("global"),
            "the global queued bucket is full across tenants"
        );
        // A claimed (running) job leaves the queued bucket, so the next queued
        // submission is accepted again.
        sqlx::query("UPDATE async_job SET status = 'running', started_at = $1 WHERE id = $2")
            .bind(now_secs())
            .bind(&first)
            .execute(&jobs.pool)
            .await
            .expect("mark the first job running");
        let _second = enqueue_id(&jobs, b).await;
        sqlx::query("DELETE FROM async_job WHERE tenant_id IN ($1, $2)")
            .bind(a)
            .bind(b)
            .execute(&jobs.pool)
            .await
            .expect("clean the test rows");
    }

    #[tokio::test]
    async fn job_metrics_snapshot_the_queue_and_count_outcomes() {
        let Some((_db_lock, jobs)) = test_jobs().await else {
            return;
        };
        sqlx::query("DELETE FROM async_job WHERE tenant_id = 'metrics-test'")
            .execute(&jobs.pool)
            .await
            .expect("clean the test rows");
        let id = match jobs
            .enqueue(KIND_TRANSCRIPTION, "{}", "metrics-test", None, None)
            .await
            .expect("enqueue a queued row")
        {
            EnqueueResult::Enqueued(id) => id,
            EnqueueResult::QueueFull(scope) => panic!("unexpected queue full ({scope})"),
        };
        jobs.metrics
            .refresh(&jobs.pool, &jobs.kinds)
            .await
            .expect("refresh the job metrics");
        let snapshot = jobs.metrics.snapshot();
        let transcription = snapshot
            .iter()
            .find(|(kind, _)| kind == KIND_TRANSCRIPTION)
            .map(|(_, m)| m.clone())
            .expect("the host's kind is in the snapshot");
        assert!(
            transcription.queued >= 1,
            "the queued row is counted: {transcription:?}"
        );
        assert!(transcription.oldest_queued_seconds >= 0.0);
        let fresh = JobMetrics::default();
        fresh.record_outcome(KIND_TRANSCRIPTION, "succeeded");
        fresh.record_outcome(KIND_TRANSCRIPTION, "failed");
        fresh.record_outcome(KIND_TRANSCRIPTION, "cancelled");
        let m = fresh.snapshot().remove(0).1;
        assert_eq!(
            (m.succeeded_total, m.failed_total, m.cancelled_total),
            (1, 1, 1)
        );
        sqlx::query("DELETE FROM async_job WHERE id = $1")
            .bind(&id)
            .execute(&jobs.pool)
            .await
            .expect("clean up the test row");
    }

    #[tokio::test]
    async fn jobs_are_scoped_to_their_tenant() {
        let Some((_db_lock, jobs)) = test_jobs().await else {
            return;
        };
        sqlx::query("DELETE FROM async_job WHERE tenant_id IN ('tenant-a', 'tenant-b')")
            .execute(&jobs.pool)
            .await
            .expect("clean the test rows");
        let id = match jobs
            .enqueue(
                KIND_TRANSCRIPTION,
                r#"{"audio_base64":"AA=="}"#,
                "tenant-a",
                Some("lic-a"),
                Some("sub-a"),
            )
            .await
            .expect("enqueue")
        {
            EnqueueResult::Enqueued(id) => id,
            EnqueueResult::QueueFull(scope) => panic!("unexpected queue full ({scope})"),
        };

        assert!(
            jobs.get(&id, "tenant-a").await.expect("get").is_some(),
            "the owning tenant reads its job"
        );
        assert!(
            jobs.get(&id, "tenant-b").await.expect("get").is_none(),
            "another tenant cannot read the job"
        );
        assert!(
            jobs.cancel(&id, "tenant-b")
                .await
                .expect("cancel")
                .is_none(),
            "another tenant cannot cancel the job"
        );
        assert_eq!(
            jobs.get(&id, "tenant-a")
                .await
                .expect("get")
                .expect("row")
                .status,
            "queued",
            "the foreign cancel changed nothing"
        );

        let cancelled = jobs
            .cancel(&id, "tenant-a")
            .await
            .expect("cancel")
            .expect("row");
        assert_eq!(cancelled.status, "cancelled");
    }
}
