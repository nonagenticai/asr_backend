//! `/metrics` — the scrape target Prometheus already has for this host.
//!
//! `clusters/strato/services/prometheus/configmap.yaml` scrapes
//! `192.0.2.20:9201/metrics` since 2026-09-12 (measured then: 200, 16
//! families, 35 samples — every one of them a generic `python_*`/`process_*`
//! family; no ASR-specific metric existed). Serving nothing here does not
//! merely lose those families: the target goes DOWN, which is the alert
//! condition, and that is exactly what the cutover to this binary would have
//! caused.
//!
//! These are the numbers this service can honestly produce without a client
//! library — what was transcribed, how much audio, and since when — plus the
//! identity series a dashboard needs to tell a fresh process from a wedged one.
//! Text format 0.0.4, which any Prometheus accepts.
//!
//! Unauthenticated on purpose: Prometheus presents no licence token, and the
//! Python route this replaces was equally open.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::gpu_lock::WAIT_BUCKETS;

/// Point-in-time GPU-lock observability for `/metrics`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuLockSnapshot {
    /// Cumulative bucket counts: `(upper_bound_seconds, count)` for each of
    /// [`WAIT_BUCKETS`]. The `+Inf` bucket is [`Self::wait_seconds_count`].
    pub wait_buckets: Vec<(f64, u64)>,
    pub wait_seconds_sum: f64,
    pub wait_seconds_count: u64,
    pub timeouts_total: u64,
    pub errors_total: u64,
}

#[derive(Debug, Default)]
struct GpuLockCounters {
    buckets: [u64; WAIT_BUCKETS.len()],
    wait_seconds_sum: f64,
    wait_seconds_count: u64,
    timeouts_total: u64,
    errors_total: u64,
}

#[derive(Debug, Default)]
pub struct Metrics {
    /// Completed transcriptions, any surface.
    pub transcriptions: AtomicU64,
    /// Audio seconds accepted for transcription, in milliseconds (integer
    /// atomics; the exposition divides).
    pub audio_millis: AtomicU64,
    /// Requests that ended at the server-side ceiling (`504 TIMEOUT` / cancel).
    pub transcription_timeouts: AtomicU64,
    /// Transcription failures that were not an admission rejection or a
    /// timeout (5xx errors, decode failures, job input errors).
    pub transcription_failures: AtomicU64,
    /// Async cost-event emits that failed (Redis unavailable / XADD refused).
    pub metering_emit_failures: AtomicU64,
    /// Shared mini2 GPU-lock wait histogram / timeout / error counters.
    gpu_lock: Mutex<GpuLockCounters>,
}

impl Metrics {
    pub fn record(&self, audio_seconds: f64) {
        self.transcriptions.fetch_add(1, Ordering::Relaxed);
        self.audio_millis
            .fetch_add((audio_seconds.max(0.0) * 1000.0) as u64, Ordering::Relaxed);
    }

    pub fn record_timeout(&self) {
        self.transcription_timeouts.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_failure(&self) {
        self.transcription_failures.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_metering_failure(&self) {
        self.metering_emit_failures.fetch_add(1, Ordering::Relaxed);
    }

    fn lock_gpu_lock(&self) -> MutexGuard<'_, GpuLockCounters> {
        self.gpu_lock.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Record one completed GPU-lock acquisition wait.
    pub fn record_gpu_lock_wait(&self, waited: Duration) {
        let secs = waited.as_secs_f64();
        let mut counters = self.lock_gpu_lock();
        counters.wait_seconds_sum += secs;
        counters.wait_seconds_count = counters.wait_seconds_count.saturating_add(1);
        for (index, bound) in WAIT_BUCKETS.iter().enumerate() {
            if secs <= *bound {
                counters.buckets[index] = counters.buckets[index].saturating_add(1);
            }
        }
    }

    /// Record the bounded GPU-lock wait expiring (`GpuLockError::Busy`).
    pub fn record_gpu_lock_timeout(&self, waited: Duration) {
        {
            let mut counters = self.lock_gpu_lock();
            counters.timeouts_total = counters.timeouts_total.saturating_add(1);
        }
        self.record_gpu_lock_wait(waited);
    }

    /// Record a GPU-lock open/flock failure.
    pub fn record_gpu_lock_error(&self) {
        let mut counters = self.lock_gpu_lock();
        counters.errors_total = counters.errors_total.saturating_add(1);
    }

    /// `/metrics` snapshot of the GPU-lock counters.
    pub fn gpu_lock_snapshot(&self) -> GpuLockSnapshot {
        let counters = self.lock_gpu_lock();
        GpuLockSnapshot {
            wait_buckets: WAIT_BUCKETS
                .iter()
                .copied()
                .zip(counters.buckets.iter().copied())
                .collect(),
            wait_seconds_sum: counters.wait_seconds_sum,
            wait_seconds_count: counters.wait_seconds_count,
            timeouts_total: counters.timeouts_total,
            errors_total: counters.errors_total,
        }
    }

    /// Render the full exposition. The async-job and GPU-lock families are
    /// rendered ONLY when configured, so a host without that subsystem keeps
    /// the body byte-identical to before the family existed.
    #[allow(clippy::too_many_arguments)] // one explicit snapshot per family keeps the tests readable
    pub fn render_full(
        &self,
        started: Instant,
        model: &str,
        version: &str,
        device: &str,
        jobs: Option<&[(String, crate::jobs::JobKindMetrics)]>,
        gpu_lock: Option<&GpuLockSnapshot>,
        admission: Option<&crate::admission::AdmissionSnapshot>,
    ) -> String {
        let since_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let process_start = since_epoch - started.elapsed().as_secs_f64();
        let transcriptions = self.transcriptions.load(Ordering::Relaxed);
        let audio_seconds = self.audio_millis.load(Ordering::Relaxed) as f64 / 1000.0;

        let mut out = String::with_capacity(1024);
        out.push_str("# HELP asr_backend_info Build identity of the running service.\n");
        out.push_str("# TYPE asr_backend_info gauge\n");
        out.push_str(&format!(
            "asr_backend_info{{version=\"{version}\",model=\"{model}\",device=\"{device}\"}} 1\n"
        ));

        out.push_str(
            "# HELP process_start_time_seconds Start time of the process since unix epoch in seconds.\n",
        );
        out.push_str("# TYPE process_start_time_seconds gauge\n");
        out.push_str(&format!("process_start_time_seconds {process_start:.3}\n"));

        out.push_str("# HELP process_uptime_seconds Seconds since this process started.\n");
        out.push_str("# TYPE process_uptime_seconds gauge\n");
        out.push_str(&format!(
            "process_uptime_seconds {:.3}\n",
            started.elapsed().as_secs_f64()
        ));

        out.push_str("# HELP asr_transcriptions_total Transcriptions completed.\n");
        out.push_str("# TYPE asr_transcriptions_total counter\n");
        out.push_str(&format!("asr_transcriptions_total {transcriptions}\n"));

        out.push_str("# HELP asr_audio_seconds_total Audio seconds transcribed.\n");
        out.push_str("# TYPE asr_audio_seconds_total counter\n");
        out.push_str(&format!("asr_audio_seconds_total {audio_seconds:.3}\n"));

        let timeouts = self.transcription_timeouts.load(Ordering::Relaxed);
        let failures = self.transcription_failures.load(Ordering::Relaxed);
        let metering_failures = self.metering_emit_failures.load(Ordering::Relaxed);
        out.push_str("# HELP asr_transcription_timeouts_total Transcriptions that hit the server-side timeout or were cancelled.\n");
        out.push_str("# TYPE asr_transcription_timeouts_total counter\n");
        out.push_str(&format!("asr_transcription_timeouts_total {timeouts}\n"));
        out.push_str("# HELP asr_transcription_failures_total Transcriptions that failed for a reason other than admission refusal or timeout.\n");
        out.push_str("# TYPE asr_transcription_failures_total counter\n");
        out.push_str(&format!("asr_transcription_failures_total {failures}\n"));
        out.push_str("# HELP asr_metering_emit_failures_total Cost-event emits that failed.\n");
        out.push_str("# TYPE asr_metering_emit_failures_total counter\n");
        out.push_str(&format!(
            "asr_metering_emit_failures_total {metering_failures}\n"
        ));

        if let Some(jobs) = jobs {
            out.push_str(
                "# HELP asr_async_jobs Jobs currently queued or running, by kind and status.\n",
            );
            out.push_str("# TYPE asr_async_jobs gauge\n");
            for (kind, m) in jobs {
                let kind = label_value(kind);
                out.push_str(&format!(
                    "asr_async_jobs{{kind=\"{kind}\",status=\"queued\"}} {}\n",
                    m.queued
                ));
                out.push_str(&format!(
                    "asr_async_jobs{{kind=\"{kind}\",status=\"running\"}} {}\n",
                    m.running
                ));
            }
            out.push_str(
                "# HELP asr_async_oldest_queued_seconds Age in seconds of the oldest queued job, by kind (0 when none).\n",
            );
            out.push_str("# TYPE asr_async_oldest_queued_seconds gauge\n");
            for (kind, m) in jobs {
                out.push_str(&format!(
                    "asr_async_oldest_queued_seconds{{kind=\"{}\"}} {}\n",
                    label_value(kind),
                    trim_float(m.oldest_queued_seconds)
                ));
            }
            out.push_str(
                "# HELP asr_async_jobs_finished_total Jobs finished by this process, by kind and outcome.\n",
            );
            out.push_str("# TYPE asr_async_jobs_finished_total counter\n");
            for (kind, m) in jobs {
                let kind = label_value(kind);
                for (outcome, value) in [
                    ("succeeded", m.succeeded_total),
                    ("failed", m.failed_total),
                    ("cancelled", m.cancelled_total),
                ] {
                    out.push_str(&format!(
                        "asr_async_jobs_finished_total{{kind=\"{kind}\",outcome=\"{outcome}\"}} {value}\n"
                    ));
                }
            }
        }

        if let Some(lock) = gpu_lock {
            out.push_str(
                "# HELP asr_gpu_lock_wait_seconds Time spent waiting for the shared mini2 GPU lock, in seconds.\n",
            );
            out.push_str("# TYPE asr_gpu_lock_wait_seconds histogram\n");
            for (bound, count) in &lock.wait_buckets {
                out.push_str(&format!(
                    "asr_gpu_lock_wait_seconds_bucket{{le=\"{}\"}} {count}\n",
                    format_bound(*bound)
                ));
            }
            out.push_str(&format!(
                "asr_gpu_lock_wait_seconds_bucket{{le=\"+Inf\"}} {}\n",
                lock.wait_seconds_count
            ));
            out.push_str(&format!(
                "asr_gpu_lock_wait_seconds_sum {}\n",
                trim_float(lock.wait_seconds_sum)
            ));
            out.push_str(&format!(
                "asr_gpu_lock_wait_seconds_count {}\n",
                lock.wait_seconds_count
            ));
            out.push_str(
                "# HELP asr_gpu_lock_timeouts_total Requests that gave up waiting for the shared GPU lock.\n",
            );
            out.push_str("# TYPE asr_gpu_lock_timeouts_total counter\n");
            out.push_str(&format!(
                "asr_gpu_lock_timeouts_total {}\n",
                lock.timeouts_total
            ));
            out.push_str("# HELP asr_gpu_lock_errors_total GPU lock open/flock failures.\n");
            out.push_str("# TYPE asr_gpu_lock_errors_total counter\n");
            out.push_str(&format!(
                "asr_gpu_lock_errors_total {}\n",
                lock.errors_total
            ));
        }

        if let Some(admission) = admission {
            let lane = label_value(admission.lane);
            out.push_str("# HELP gpu_admission_active Requests currently holding a GPU lane slot (work in flight).\n");
            out.push_str("# TYPE gpu_admission_active gauge\n");
            out.push_str(&format!(
                "gpu_admission_active{{lane=\"{lane}\"}} {}\n",
                admission.active
            ));
            out.push_str(
                "# HELP gpu_admission_waiting Requests currently queued for a GPU lane slot.\n",
            );
            out.push_str("# TYPE gpu_admission_waiting gauge\n");
            out.push_str(&format!(
                "gpu_admission_waiting{{lane=\"{lane}\"}} {}\n",
                admission.waiting
            ));
            out.push_str("# HELP gpu_admission_rejected_total Requests refused by a GPU lane with 503, by reason (full|timeout).\n");
            out.push_str("# TYPE gpu_admission_rejected_total counter\n");
            out.push_str(&format!(
                "gpu_admission_rejected_total{{lane=\"{lane}\",reason=\"full\"}} {}\n",
                admission.rejected_full
            ));
            out.push_str(&format!(
                "gpu_admission_rejected_total{{lane=\"{lane}\",reason=\"timeout\"}} {}\n",
                admission.rejected_timeout
            ));
            out.push_str("# HELP gpu_admission_wait_seconds Time from arrival at a GPU lane to admission (or timeout rejection).\n");
            out.push_str("# TYPE gpu_admission_wait_seconds histogram\n");
            for (bound, count) in &admission.wait_buckets {
                out.push_str(&format!(
                    "gpu_admission_wait_seconds_bucket{{lane=\"{lane}\",le=\"{}\"}} {count}\n",
                    format_bound(*bound)
                ));
            }
            out.push_str(&format!(
                "gpu_admission_wait_seconds_bucket{{lane=\"{lane}\",le=\"+Inf\"}} {}\n",
                admission.wait_seconds_count
            ));
            out.push_str(&format!(
                "gpu_admission_wait_seconds_sum{{lane=\"{lane}\"}} {}\n",
                trim_float(admission.wait_seconds_sum)
            ));
            out.push_str(&format!(
                "gpu_admission_wait_seconds_count{{lane=\"{lane}\"}} {}\n",
                admission.wait_seconds_count
            ));
            out.push_str("# HELP gpu_admission_service_seconds Time a GPU lane slot was held (admission to release, i.e. the work itself).\n");
            out.push_str("# TYPE gpu_admission_service_seconds histogram\n");
            for (bound, count) in &admission.service_buckets {
                out.push_str(&format!(
                    "gpu_admission_service_seconds_bucket{{lane=\"{lane}\",le=\"{}\"}} {count}\n",
                    format_bound(*bound)
                ));
            }
            out.push_str(&format!(
                "gpu_admission_service_seconds_bucket{{lane=\"{lane}\",le=\"+Inf\"}} {}\n",
                admission.service_seconds_count
            ));
            out.push_str(&format!(
                "gpu_admission_service_seconds_sum{{lane=\"{lane}\"}} {}\n",
                trim_float(admission.service_seconds_sum)
            ));
            out.push_str(&format!(
                "gpu_admission_service_seconds_count{{lane=\"{lane}\"}} {}\n",
                admission.service_seconds_count
            ));
        }
        out
    }
}

/// Bucket upper bounds render like Prometheus examples: whole seconds as
/// integers, fractional bounds with their exact decimal (`0.1`, `0.5`).
fn format_bound(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{}", value as u64)
    } else {
        format!("{value}")
    }
}

/// Escape a Prometheus label value (`\\`, `"`, newline).
fn label_value(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Whole-second ages render as integers; anything else with three decimals.
fn trim_float(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{}", value as u64)
    } else {
        format!("{value:.3}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_prometheus_text_with_the_service_identity() {
        let m = Metrics::default();
        m.record(2.5);
        m.record(1.5);
        let body = m.render_full(
            Instant::now(),
            "ggml-large-v3-turbo-q5_0",
            "0.1.0",
            "metal",
            None,
            None,
            None,
        );
        assert!(body.contains(
            "asr_backend_info{version=\"0.1.0\",model=\"ggml-large-v3-turbo-q5_0\",device=\"metal\"} 1"
        ));
        assert!(body.contains("asr_transcriptions_total 2"));
        assert!(body.contains("asr_audio_seconds_total 4.000"));
        // Every series needs its TYPE line: an exposition a scraper has to
        // guess at is one it will mis-type.
        for name in [
            "asr_transcriptions_total",
            "asr_audio_seconds_total",
            "process_uptime_seconds",
        ] {
            assert!(
                body.contains(&format!("# TYPE {name} ")),
                "{name} has no TYPE"
            );
        }
        assert!(body.ends_with('\n'));
    }

    /// `process_start_time_seconds` and `process_uptime_seconds` change between
    /// two calls; every other line of the exposition must be identical.
    fn time_stable(body: &str) -> Vec<&str> {
        body.lines()
            .filter(|line| {
                !line.starts_with("process_start_time_seconds ")
                    && !line.starts_with("process_uptime_seconds ")
            })
            .collect()
    }

    #[test]
    fn async_job_families_render_only_when_jobs_are_configured() {
        use crate::jobs::JobKindMetrics;
        let m = Metrics::default();
        let base = m.render_full(Instant::now(), "model", "0.1.0", "metal", None, None, None);
        assert_eq!(
            time_stable(&m.render_full(
                Instant::now(),
                "model",
                "0.1.0",
                "metal",
                None,
                None,
                None
            )),
            time_stable(&base)
        );
        let jobs = vec![(
            "transcription".to_owned(),
            JobKindMetrics {
                queued: 1,
                running: 2,
                oldest_queued_seconds: 30.0,
                succeeded_total: 5,
                failed_total: 1,
                cancelled_total: 2,
            },
        )];
        let body = m.render_full(
            Instant::now(),
            "model",
            "0.1.0",
            "metal",
            Some(&jobs),
            None,
            None,
        );
        assert!(body.contains("asr_async_jobs{kind=\"transcription\",status=\"queued\"} 1\n"));
        assert!(body.contains("asr_async_jobs{kind=\"transcription\",status=\"running\"} 2\n"));
        assert!(body.contains("asr_async_oldest_queued_seconds{kind=\"transcription\"} 30\n"));
        assert!(body.contains(
            "asr_async_jobs_finished_total{kind=\"transcription\",outcome=\"succeeded\"} 5\n"
        ));
        assert!(!base.contains("asr_async_"));
    }

    #[test]
    fn gpu_lock_families_render_only_when_configured() {
        let m = Metrics::default();
        let base = m.render_full(Instant::now(), "model", "0.1.0", "metal", None, None, None);
        assert!(!base.contains("asr_gpu_lock_"));
        // Recording without rendering keeps the no-lock body byte-identical.
        m.record_gpu_lock_wait(Duration::from_millis(200));
        assert_eq!(
            time_stable(&m.render_full(
                Instant::now(),
                "model",
                "0.1.0",
                "metal",
                None,
                None,
                None
            )),
            time_stable(&base)
        );
        m.record_gpu_lock_timeout(Duration::from_millis(1000));
        m.record_gpu_lock_error();
        let snapshot = m.gpu_lock_snapshot();
        assert_eq!(snapshot.wait_seconds_count, 2);
        assert_eq!(snapshot.timeouts_total, 1);
        assert_eq!(snapshot.errors_total, 1);
        let body = m.render_full(
            Instant::now(),
            "model",
            "0.1.0",
            "metal",
            None,
            Some(&snapshot),
            None,
        );
        assert!(body.contains("asr_gpu_lock_wait_seconds_bucket{le=\"0.1\"} 0\n"));
        assert!(body.contains("asr_gpu_lock_wait_seconds_bucket{le=\"0.5\"} 1\n"));
        assert!(body.contains("asr_gpu_lock_wait_seconds_bucket{le=\"1\"} 2\n"));
        assert!(body.contains("asr_gpu_lock_wait_seconds_bucket{le=\"+Inf\"} 2\n"));
        assert!(body.contains("asr_gpu_lock_wait_seconds_sum 1.200\n"));
        assert!(body.contains("asr_gpu_lock_wait_seconds_count 2\n"));
        assert!(body.contains("asr_gpu_lock_timeouts_total 1\n"));
        assert!(body.contains("asr_gpu_lock_errors_total 1\n"));
    }

    #[test]
    fn gpu_admission_families_render_with_the_w2v_names() {
        use crate::admission::{AdmissionGate, TRANSCRIBE_LANE};
        let gate = AdmissionGate::new(
            TRANSCRIBE_LANE,
            crate::admission::LaneConfig::transcribe_default(),
        );
        let snapshot = gate.snapshot();
        let m = Metrics::default();
        let base = m.render_full(Instant::now(), "model", "0.1.0", "metal", None, None, None);
        assert!(!base.contains("gpu_admission_"));
        let body = m.render_full(
            Instant::now(),
            "model",
            "0.1.0",
            "metal",
            None,
            None,
            Some(&snapshot),
        );
        for line in [
            "gpu_admission_active{lane=\"transcribe\"} 0\n",
            "gpu_admission_waiting{lane=\"transcribe\"} 0\n",
            "gpu_admission_rejected_total{lane=\"transcribe\",reason=\"full\"} 0\n",
            "gpu_admission_rejected_total{lane=\"transcribe\",reason=\"timeout\"} 0\n",
            "gpu_admission_wait_seconds_bucket{lane=\"transcribe\",le=\"0.005\"} 0\n",
            "gpu_admission_wait_seconds_bucket{lane=\"transcribe\",le=\"+Inf\"} 0\n",
            "gpu_admission_service_seconds_bucket{lane=\"transcribe\",le=\"600\"} 0\n",
            "gpu_admission_service_seconds_count{lane=\"transcribe\"} 0\n",
        ] {
            assert!(body.contains(line), "missing {line:?}");
        }
        for name in [
            "gpu_admission_active",
            "gpu_admission_waiting",
            "gpu_admission_rejected_total",
            "gpu_admission_wait_seconds",
            "gpu_admission_service_seconds",
        ] {
            assert!(
                body.contains(&format!("# TYPE {name} ")),
                "{name} has no TYPE"
            );
        }
    }
}
