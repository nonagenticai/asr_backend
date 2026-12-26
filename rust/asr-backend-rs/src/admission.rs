//! GPU admission control for the `transcribe` lane.
//!
//! Port of `w2v_common.admission` (the Python service's `asr_backend#34`):
//! one lane per GPU resource admits at most `max_active` requests at once,
//! queues at most `max_waiting` more in strict arrival order, and refuses
//! everything else with `503 gpu_busy` + `Retry-After`. The gate never emits
//! 429. Owner ruling (2026-10-15): global FCFS, no per-tenant fairness at this
//! layer; callers own their concurrency.
//!
//! Contract mirrored from the Python reference:
//! - `GPU_LANE_TRANSCRIBE_MAX_ACTIVE` (default 1), `_MAX_WAITING` (8),
//!   `_MAX_WAIT_S` (60), `_SEED_S` (10). A set-but-unparseable value fails
//!   boot (the config is read once in `Config::from_env`).
//! - Rejections: `reason="full"` (queue full, immediate) or `reason="timeout"`
//!   (waited past `max_wait_s`). `Retry-After` =
//!   `ceil(ewma_service_s * (position + 1) / max_active)`, clamped 1..120.
//! - A waiter that is dropped (client disconnected) leaves the queue without
//!   decoding and without incrementing the rejection counter.
//! - Metrics: `gpu_admission_{active,waiting,rejected_total,wait_seconds,
//!   service_seconds}` labelled `lane="transcribe"`.
//!
//! The slot is released by the blocking decode task's guard, NOT when the
//! awaiting handler future is dropped: a timed-out client leaves a thread on
//! the GPU, and releasing its slot early would admit the next request into a
//! Metal device that is still busy. The same guard move keeps the shared mini2
//! flock (`gpu_lock.rs`) held until the decode really stops.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// The lane name every metric/rejection body carries.
pub const TRANSCRIBE_LANE: &str = "transcribe";

const RETRY_AFTER_MIN_S: u64 = 1;
const RETRY_AFTER_MAX_S: u64 = 120;
const DEFAULT_SEED_S: f64 = 10.0;
const MAX_ACTIVE_LIMIT: usize = 256;
const MAX_WAITING_LIMIT: usize = 10_000;
const MAX_SECONDS_LIMIT: f64 = 3600.0;
const EWMA_ALPHA: f64 = 0.2;

/// `gpu_admission_wait_seconds` buckets, verbatim from `w2v_common.observability.metrics`.
pub const WAIT_BUCKETS: &[f64] = &[
    0.005, 0.05, 0.25, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
];
/// `gpu_admission_service_seconds` buckets, verbatim from `w2v_common.observability.metrics`.
pub const SERVICE_BUCKETS: &[f64] = &[
    0.05, 0.25, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0,
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaneConfig {
    pub max_active: usize,
    pub max_waiting: usize,
    pub max_wait_s: f64,
    pub seed_s: f64,
}

impl LaneConfig {
    /// The issue's code defaults: 1 active / 8 waiting / 60 s.
    pub fn transcribe_default() -> Self {
        Self {
            max_active: 1,
            max_waiting: 8,
            max_wait_s: 60.0,
            seed_s: DEFAULT_SEED_S,
        }
    }

    /// `GPU_LANE_<NAME>_MAX_ACTIVE|_MAX_WAITING|_MAX_WAIT_S|_SEED_S` overrides.
    /// A set-but-unparseable value is an error (fail loud at startup).
    pub fn from_env(lane: &str, default: Self) -> Result<Self, String> {
        Self::from_lookup(lane, default, |key| std::env::var(key).ok())
    }

    fn from_lookup(
        lane: &str,
        default: Self,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<Self, String> {
        let prefix = env_prefix(lane);
        let raw = |suffix: &str| {
            lookup(&format!("{prefix}{suffix}"))
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        };
        let mut cfg = default;

        if let Some(value) = raw("MAX_ACTIVE") {
            cfg.max_active = value
                .parse()
                .map_err(|_| format!("{prefix}MAX_ACTIVE={value:?} is not a valid int"))?;
        }
        if let Some(value) = raw("MAX_WAITING") {
            cfg.max_waiting = value
                .parse()
                .map_err(|_| format!("{prefix}MAX_WAITING={value:?} is not a valid int"))?;
        }
        if let Some(value) = raw("MAX_WAIT_S") {
            cfg.max_wait_s = value
                .parse()
                .map_err(|_| format!("{prefix}MAX_WAIT_S={value:?} is not a valid float"))?;
        }
        if let Some(value) = raw("SEED_S") {
            cfg.seed_s = value
                .parse()
                .map_err(|_| format!("{prefix}SEED_S={value:?} is not a valid float"))?;
        }
        cfg.validate(&prefix)?;
        Ok(cfg)
    }

    fn validate(&self, prefix: &str) -> Result<(), String> {
        if !(1..=MAX_ACTIVE_LIMIT).contains(&self.max_active) {
            return Err(format!(
                "{prefix}MAX_ACTIVE must be in 1..={MAX_ACTIVE_LIMIT}, got {}",
                self.max_active
            ));
        }
        if self.max_waiting > MAX_WAITING_LIMIT {
            return Err(format!(
                "{prefix}MAX_WAITING must be in 0..={MAX_WAITING_LIMIT}, got {}",
                self.max_waiting
            ));
        }
        for (name, value) in [("MAX_WAIT_S", self.max_wait_s), ("SEED_S", self.seed_s)] {
            if !(value.is_finite() && value > 0.0 && value <= MAX_SECONDS_LIMIT) {
                return Err(format!(
                    "{prefix}{name} must be finite and in (0, {MAX_SECONDS_LIMIT}], got {value}"
                ));
            }
        }
        Ok(())
    }
}

/// `"tts-main"` -> `"GPU_LANE_TTS_MAIN_"` (same transform as the Python gate).
pub fn env_prefix(lane: &str) -> String {
    let mut cleaned = String::with_capacity(lane.len());
    for ch in lane.chars() {
        if ch.is_ascii_alphanumeric() {
            cleaned.push(ch.to_ascii_uppercase());
        } else {
            cleaned.push('_');
        }
    }
    format!("GPU_LANE_{cleaned}_")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmissionError {
    /// `503 gpu_busy` + `Retry-After: retry_after_s`.
    Busy {
        retry_after_s: u64,
        reason: &'static str,
    },
    /// The gate is shut down; no new work is admitted.
    Closed,
}

#[derive(Debug, Clone, Default)]
struct Histogram {
    buckets: Vec<u64>,
    sum: f64,
    count: u64,
}

impl Histogram {
    fn new(bounds: &[f64]) -> Self {
        Self {
            buckets: vec![0; bounds.len()],
            sum: 0.0,
            count: 0,
        }
    }

    fn observe(&mut self, seconds: f64, bounds: &[f64]) {
        let seconds = seconds.max(0.0);
        self.sum += seconds;
        self.count = self.count.saturating_add(1);
        for (index, bound) in bounds.iter().enumerate() {
            if seconds <= *bound {
                self.buckets[index] = self.buckets[index].saturating_add(1);
            }
        }
    }

    fn cumulative(&self, bounds: &[f64]) -> Vec<(f64, u64)> {
        bounds
            .iter()
            .copied()
            .zip(self.buckets.iter().copied())
            .collect()
    }
}

struct LaneState {
    active: usize,
    waiting: usize,
    ewma: f64,
    closed: bool,
    rejected_full: u64,
    rejected_timeout: u64,
    wait: Histogram,
    service: Histogram,
}

/// Point-in-time admission metrics for `/metrics`.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmissionSnapshot {
    pub lane: &'static str,
    pub active: u64,
    pub waiting: u64,
    pub rejected_full: u64,
    pub rejected_timeout: u64,
    pub wait_buckets: Vec<(f64, u64)>,
    pub wait_seconds_sum: f64,
    pub wait_seconds_count: u64,
    pub service_buckets: Vec<(f64, u64)>,
    pub service_seconds_sum: f64,
    pub service_seconds_count: u64,
}

pub struct AdmissionGate {
    lane: &'static str,
    config: LaneConfig,
    sem: Arc<Semaphore>,
    state: Mutex<LaneState>,
}

impl AdmissionGate {
    pub fn new(lane: &'static str, config: LaneConfig) -> Self {
        Self {
            lane,
            config,
            sem: Arc::new(Semaphore::new(config.max_active)),
            state: Mutex::new(LaneState {
                active: 0,
                waiting: 0,
                ewma: config.seed_s,
                closed: false,
                rejected_full: 0,
                rejected_timeout: 0,
                wait: Histogram::new(WAIT_BUCKETS),
                service: Histogram::new(SERVICE_BUCKETS),
            }),
        }
    }

    pub fn lane(&self) -> &'static str {
        self.lane
    }

    fn lock(&self) -> MutexGuard<'_, LaneState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Stop admitting new work (graceful shutdown). Already-admitted slots
    /// finish normally; queued waiters observe `Closed` when woken/checked.
    pub fn close(&self) {
        self.lock().closed = true;
    }

    pub fn snapshot(&self) -> AdmissionSnapshot {
        let st = self.lock();
        AdmissionSnapshot {
            lane: self.lane,
            active: st.active as u64,
            waiting: st.waiting as u64,
            rejected_full: st.rejected_full,
            rejected_timeout: st.rejected_timeout,
            wait_buckets: st.wait.cumulative(WAIT_BUCKETS),
            wait_seconds_sum: st.wait.sum,
            wait_seconds_count: st.wait.count,
            service_buckets: st.service.cumulative(SERVICE_BUCKETS),
            service_seconds_sum: st.service.sum,
            service_seconds_count: st.service.count,
        }
    }

    /// Take a slot, queue for one, or refuse. Mirrors `Lane.acquire` in
    /// `w2v_common.admission.gate`.
    ///
    /// A caller that drops this future while queued leaves the queue without
    /// taking a permit (`WaitingGuard`), so a disconnected client never decodes.
    pub async fn acquire(self: &Arc<Self>) -> Result<AdmissionPermit, AdmissionError> {
        let arrival = Instant::now();

        // Fast path: an unclaimed slot and no queue. try_acquire runs under the
        // state lock so a newcomer can never overtake a queued waiter.
        {
            let mut st = self.lock();
            if st.closed {
                return Err(AdmissionError::Closed);
            }
            if st.active < self.config.max_active
                && st.waiting == 0
                && let Ok(permit) = Arc::clone(&self.sem).try_acquire_owned()
            {
                st.active += 1;
                st.wait
                    .observe(arrival.elapsed().as_secs_f64(), WAIT_BUCKETS);
                drop(st);
                return Ok(AdmissionPermit::new(Arc::clone(self), permit, arrival));
            }
        }

        let mut waiter = {
            let mut st = self.lock();
            if st.closed {
                return Err(AdmissionError::Closed);
            }
            // The fast path failed: either the lane is full or a queue exists.
            // Re-check that a slot did not free between the two locks.
            if st.active < self.config.max_active
                && st.waiting == 0
                && let Ok(permit) = Arc::clone(&self.sem).try_acquire_owned()
            {
                st.active += 1;
                st.wait
                    .observe(arrival.elapsed().as_secs_f64(), WAIT_BUCKETS);
                drop(st);
                return Ok(AdmissionPermit::new(Arc::clone(self), permit, arrival));
            }
            if st.waiting >= self.config.max_waiting {
                let position = st.waiting;
                let retry_after = retry_after(st.ewma, position, self.config.max_active);
                st.rejected_full = st.rejected_full.saturating_add(1);
                let active = st.active;
                drop(st);
                tracing::warn!(
                    lane = self.lane,
                    reason = "full",
                    active,
                    waiting = position,
                    retry_after,
                    "gpu_admission_rejected"
                );
                return Err(AdmissionError::Busy {
                    retry_after_s: retry_after,
                    reason: "full",
                });
            }
            st.waiting += 1;
            WaitingGuard {
                gate: Arc::clone(self),
                armed: true,
            }
        };

        let wait_for = Duration::from_secs_f64(self.config.max_wait_s);
        match tokio::time::timeout(wait_for, Arc::clone(&self.sem).acquire_owned()).await {
            Ok(Ok(permit)) => {
                waiter.armed = false;
                let admitted = Instant::now();
                {
                    let mut st = self.lock();
                    st.waiting = st.waiting.saturating_sub(1);
                    st.wait.observe(
                        admitted.saturating_duration_since(arrival).as_secs_f64(),
                        WAIT_BUCKETS,
                    );
                    st.active += 1;
                }
                Ok(AdmissionPermit::new(Arc::clone(self), permit, admitted))
            }
            Ok(Err(_closed)) => {
                // The semaphore is never closed by this module; treat as Closed.
                waiter.armed = false;
                let mut st = self.lock();
                st.waiting = st.waiting.saturating_sub(1);
                Err(AdmissionError::Closed)
            }
            Err(_elapsed) => {
                waiter.armed = false;
                let timed_out = Instant::now();
                let (retry_after, position, active) = {
                    let mut st = self.lock();
                    st.waiting = st.waiting.saturating_sub(1);
                    st.wait.observe(
                        timed_out.saturating_duration_since(arrival).as_secs_f64(),
                        WAIT_BUCKETS,
                    );
                    let position = st.waiting;
                    let retry_after = retry_after(st.ewma, position, self.config.max_active);
                    st.rejected_timeout = st.rejected_timeout.saturating_add(1);
                    (retry_after, position, st.active)
                };
                tracing::warn!(
                    lane = self.lane,
                    reason = "timeout",
                    active,
                    waiting = position,
                    retry_after,
                    "gpu_admission_rejected"
                );
                Err(AdmissionError::Busy {
                    retry_after_s: retry_after,
                    reason: "timeout",
                })
            }
        }
    }
}

fn retry_after(ewma: f64, position: usize, max_active: usize) -> u64 {
    let raw = (ewma * (position as f64 + 1.0) / max_active as f64).ceil();
    if !raw.is_finite() {
        return RETRY_AFTER_MAX_S;
    }
    (raw as i64).clamp(RETRY_AFTER_MIN_S as i64, RETRY_AFTER_MAX_S as i64) as u64
}

/// A queued request. If the awaiting future is dropped before admission
/// (client disconnected), `Drop` removes it from the waiting gauge; no slot is
/// taken, no rejection is counted, and the decode never runs.
struct WaitingGuard {
    gate: Arc<AdmissionGate>,
    armed: bool,
}

impl Drop for WaitingGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut st = self.gate.lock();
            st.waiting = st.waiting.saturating_sub(1);
        }
    }
}

/// One admitted slot. Dropping it records the service time, updates the EWMA
/// and releases the semaphore permit. Move it into the blocking decode task so
/// the slot is held until the decode really returns.
pub struct AdmissionPermit {
    gate: Arc<AdmissionGate>,
    permit: Option<OwnedSemaphorePermit>,
    admitted: Instant,
    record: bool,
}

impl AdmissionPermit {
    fn new(gate: Arc<AdmissionGate>, permit: OwnedSemaphorePermit, admitted: Instant) -> Self {
        Self {
            gate,
            permit: Some(permit),
            admitted,
            record: true,
        }
    }

    /// Release the slot without recording service time (the gate closed or the
    /// request was abandoned before any work ran).
    pub fn release_without_record(mut self) {
        self.record = false;
        drop(self);
    }
}

impl std::fmt::Debug for AdmissionPermit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdmissionPermit")
            .field("lane", &self.gate.lane)
            .field("record", &self.record)
            .finish()
    }
}

impl Drop for AdmissionPermit {
    fn drop(&mut self) {
        let now = Instant::now();
        {
            let mut st = self.gate.lock();
            if self.record {
                let service = now.saturating_duration_since(self.admitted).as_secs_f64();
                st.service.observe(service, SERVICE_BUCKETS);
                st.ewma = EWMA_ALPHA * service + (1.0 - EWMA_ALPHA) * st.ewma;
            }
            st.active = st.active.saturating_sub(1);
        }
        // The OwnedSemaphorePermit drops after this body, waking the next waiter.
        drop(self.permit.take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(max_active: usize, max_waiting: usize, max_wait_s: f64) -> Arc<AdmissionGate> {
        Arc::new(AdmissionGate::new(
            TRANSCRIBE_LANE,
            LaneConfig {
                max_active,
                max_waiting,
                max_wait_s,
                seed_s: DEFAULT_SEED_S,
            },
        ))
    }

    #[test]
    fn code_defaults_are_the_issue_numbers() {
        let cfg = LaneConfig::transcribe_default();
        assert_eq!(
            (cfg.max_active, cfg.max_waiting, cfg.max_wait_s),
            (1, 8, 60.0)
        );
        assert_eq!(env_prefix("transcribe"), "GPU_LANE_TRANSCRIBE_");
        assert_eq!(env_prefix("tts-main"), "GPU_LANE_TTS_MAIN_");
    }

    #[test]
    fn env_overrides_and_malformed_values_fail_loud() {
        let default = LaneConfig::transcribe_default();
        let cfg = LaneConfig::from_lookup("transcribe", default, |key| match key {
            "GPU_LANE_TRANSCRIBE_MAX_ACTIVE" => Some("1".into()),
            "GPU_LANE_TRANSCRIBE_MAX_WAITING" => Some("64".into()),
            "GPU_LANE_TRANSCRIBE_MAX_WAIT_S" => Some("120".into()),
            _ => None,
        })
        .expect("valid overrides");
        assert_eq!(
            (cfg.max_active, cfg.max_waiting, cfg.max_wait_s),
            (1, 64, 120.0)
        );

        let err = LaneConfig::from_lookup("transcribe", default, |key| match key {
            "GPU_LANE_TRANSCRIBE_MAX_ACTIVE" => Some("zero".into()),
            _ => None,
        })
        .expect_err("malformed value");
        assert!(err.contains("GPU_LANE_TRANSCRIBE_MAX_ACTIVE"), "{err}");

        let err = LaneConfig::from_lookup("transcribe", default, |key| match key {
            "GPU_LANE_TRANSCRIBE_MAX_WAITING" => Some("-1".into()),
            _ => None,
        })
        .expect_err("negative waiting");
        assert!(err.contains("not a valid int"), "{err}");

        let err = LaneConfig::from_lookup("transcribe", default, |key| match key {
            "GPU_LANE_TRANSCRIBE_MAX_WAIT_S" => Some("nan".into()),
            _ => None,
        })
        .expect_err("nan wait");
        assert!(err.contains("MAX_WAIT_S"), "{err}");
    }

    #[tokio::test]
    async fn burst_admits_the_lane_and_rejects_the_rest_immediately() {
        let gate = gate(1, 2, 5.0);
        let first = gate.acquire().await.expect("first admitted");
        let snap = gate.snapshot();
        assert_eq!((snap.active, snap.waiting), (1, 0));

        let g1 = Arc::clone(&gate);
        let w1 = tokio::spawn(async move { g1.acquire().await });
        let g2 = Arc::clone(&gate);
        let w2 = tokio::spawn(async move { g2.acquire().await });
        // Let both reach the queue.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let snap = gate.snapshot();
        assert_eq!((snap.active, snap.waiting), (1, 2));

        let rejected = gate.acquire().await.expect_err("queue full");
        match rejected {
            AdmissionError::Busy {
                retry_after_s,
                reason,
            } => {
                assert_eq!(reason, "full");
                assert!((1..=120).contains(&retry_after_s), "{retry_after_s}");
            }
            other => panic!("unexpected {other:?}"),
        }
        let snap = gate.snapshot();
        assert_eq!(snap.rejected_full, 1);
        assert_eq!(snap.active, 1);
        assert_eq!(snap.waiting, 2);

        drop(first);
        let second = w1.await.expect("join").expect("first waiter admitted");
        let snap = gate.snapshot();
        assert_eq!((snap.active, snap.waiting), (1, 1));
        drop(second);
        let third = w2.await.expect("join").expect("second waiter admitted");
        drop(third);
        let snap = gate.snapshot();
        assert_eq!((snap.active, snap.waiting), (0, 0));
        assert_eq!(snap.service_seconds_count, 3);
        assert_eq!(snap.wait_seconds_count, 3);
    }

    #[tokio::test]
    async fn a_waiter_past_max_wait_is_rejected_as_timeout() {
        let gate = gate(1, 8, 0.1);
        let _first = gate.acquire().await.expect("first admitted");
        let err = gate.acquire().await.expect_err("times out");
        match err {
            AdmissionError::Busy {
                retry_after_s,
                reason,
            } => {
                assert_eq!(reason, "timeout");
                assert!((1..=120).contains(&retry_after_s));
            }
            other => panic!("unexpected {other:?}"),
        }
        let snap = gate.snapshot();
        assert_eq!(snap.rejected_timeout, 1);
        assert_eq!(snap.waiting, 0);
        assert_eq!(snap.active, 1);
        // Both the admitted first request (fast path) and the timed-out waiter
        // observe a wait, matching w2v_common (which observes on every admission).
        assert_eq!(snap.wait_seconds_count, 2);
    }

    #[tokio::test]
    async fn a_dropped_waiter_leaves_the_queue_without_decoding() {
        let gate = gate(1, 8, 5.0);
        let first = gate.acquire().await.expect("first admitted");
        let g = Arc::clone(&gate);
        let waiter = tokio::spawn(async move { g.acquire().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(gate.snapshot().waiting, 1);
        waiter.abort();
        let _ = waiter.await;
        // The aborted acquire's WaitingGuard ran on drop (or will after the task settles).
        tokio::time::sleep(Duration::from_millis(20)).await;
        let snap = gate.snapshot();
        assert_eq!(snap.waiting, 0);
        assert_eq!(snap.active, 1);
        assert_eq!(snap.rejected_full, 0);
        assert_eq!(snap.rejected_timeout, 0);
        drop(first);
        // The aborted waiter never took a slot.
        let next = gate.acquire().await.expect("slot is free");
        drop(next);
        let snap = gate.snapshot();
        assert_eq!((snap.active, snap.waiting), (0, 0));
    }

    #[tokio::test]
    async fn a_closed_gate_refuses_new_work() {
        let gate = gate(1, 1, 0.1);
        gate.close();
        assert_eq!(
            gate.acquire().await.expect_err("closed"),
            AdmissionError::Closed
        );
    }

    #[tokio::test]
    async fn release_without_record_skips_the_service_histogram() {
        let gate = gate(1, 1, 1.0);
        let permit = gate.acquire().await.expect("admitted");
        permit.release_without_record();
        let snap = gate.snapshot();
        assert_eq!(snap.active, 0);
        assert_eq!(snap.service_seconds_count, 0);
    }
}
