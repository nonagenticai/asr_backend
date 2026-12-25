//! Shared GPU admission on mini2.
//!
//! The text host (`mlx-inference-server`), docling-serve and this ASR service
//! share one 16 GiB GPU. Holding an exclusive advisory `flock` on
//! `GPU_LOCK_FILE` (`/tmp/mini2-gpu.lock`) around one Whisper decode keeps them
//! from time-slicing the Metal device (which previously surfaced as
//! `Insufficient Memory`). Unset `GPU_LOCK_FILE` disables the lock. `0` wait
//! means try once.
//!
//! Every acquisition records its wait in the `/metrics` histogram and a
//! timeout or IO failure in its counter (`crate::metrics::Metrics`), so lock
//! contention is visible in Prometheus instead of only in logs.

use std::fs::{File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::time::{Duration, Instant};

use crate::metrics::Metrics;

/// Upper bounds (seconds) of the GPU-lock wait histogram buckets. They line up
/// with the caller budgets the lock sits inside: the 60 s mini2 lock wait,
/// the 300 s docling proxy wait and the 480 s ASR decode ceiling.
pub const WAIT_BUCKETS: &[f64] = &[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0];

/// One held lock; dropping the file releases the flock.
#[derive(Debug)]
pub struct GpuLockGuard {
    _file: File,
}

#[derive(Debug)]
pub enum GpuLockError {
    /// The lock stayed held for the whole wait.
    Busy(Duration),
    /// The lock file could not be opened or flock failed unexpectedly.
    Io(String),
}

/// Acquire the exclusive lock at `path`, waiting at most `wait`. `metrics`
/// receives the wait/timeout/error observation (None in unit tests without a
/// `Metrics` handle).
pub async fn acquire(
    path: &str,
    wait: Duration,
    metrics: Option<&Metrics>,
) -> Result<GpuLockGuard, GpuLockError> {
    let file = match OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
    {
        Ok(file) => file,
        Err(e) => {
            if let Some(metrics) = metrics {
                metrics.record_gpu_lock_error();
            }
            return Err(GpuLockError::Io(format!("open {path}: {e}")));
        }
    };
    let fd = file.as_raw_fd();
    let started = Instant::now();
    loop {
        // SAFETY: `fd` is a valid descriptor owned by `file` for this call.
        let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            if let Some(metrics) = metrics {
                metrics.record_gpu_lock_wait(started.elapsed());
            }
            return Ok(GpuLockGuard { _file: file });
        }
        let err = std::io::Error::last_os_error();
        let would_block = matches!(
            err.raw_os_error(),
            Some(code) if code == libc::EWOULDBLOCK || code == libc::EAGAIN
        );
        if !would_block {
            if let Some(metrics) = metrics {
                metrics.record_gpu_lock_error();
            }
            return Err(GpuLockError::Io(format!("flock {path}: {err}")));
        }
        if started.elapsed() >= wait {
            if let Some(metrics) = metrics {
                metrics.record_gpu_lock_timeout(started.elapsed());
            }
            return Err(GpuLockError::Busy(wait));
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_lock_path(tag: &str) -> String {
        std::env::temp_dir()
            .join(format!(
                "asr-gpu-lock-test-{tag}-{}.lock",
                uuid::Uuid::now_v7()
            ))
            .to_string_lossy()
            .into_owned()
    }

    #[tokio::test]
    async fn a_held_lock_times_out_and_records_waits() {
        let path = temp_lock_path("busy");
        let metrics = Metrics::default();
        let _held = acquire(&path, Duration::from_secs(1), Some(&metrics))
            .await
            .expect("first acquisition");
        let err = acquire(&path, Duration::from_millis(150), Some(&metrics))
            .await
            .expect_err("held by the first");
        assert!(matches!(err, GpuLockError::Busy(_)), "{err:?}");
        let snapshot = metrics.gpu_lock_snapshot();
        assert_eq!(snapshot.timeouts_total, 1);
        assert_eq!(snapshot.wait_seconds_count, 2);
        assert_eq!(snapshot.errors_total, 0);
        assert_eq!(
            snapshot.wait_buckets[0].1, 1,
            "first acquisition waited <= 0.1 s"
        );
        assert_eq!(
            snapshot.wait_buckets[1].1, 2,
            "both waits are <= 0.5 s (first immediate, second timed out at ~150-200 ms)"
        );
        assert_eq!(snapshot.wait_buckets[2].1, 2, "both waits are <= 1 s");
        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn an_unusable_lock_path_counts_an_error() {
        let dir = std::env::temp_dir();
        let metrics = Metrics::default();
        // A directory cannot be opened as a lock file.
        let err = acquire(
            &dir.to_string_lossy(),
            Duration::from_secs(1),
            Some(&metrics),
        )
        .await
        .expect_err("directory is not a lock file");
        assert!(matches!(err, GpuLockError::Io(_)), "{err:?}");
        let snapshot = metrics.gpu_lock_snapshot();
        assert_eq!(snapshot.errors_total, 1);
        assert_eq!(snapshot.wait_seconds_count, 0);
    }
}
