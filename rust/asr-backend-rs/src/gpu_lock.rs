//! Shared GPU admission on mini2.
//!
//! The text host (`mlx-inference-server`), docling-serve and this ASR service
//! share one 16 GiB GPU. Holding an exclusive advisory `flock` on
//! `GPU_LOCK_FILE` (`/tmp/mini2-gpu.lock`) around one Whisper decode keeps them
//! from time-slicing the Metal device (which previously surfaced as
//! `Insufficient Memory`). Unset `GPU_LOCK_FILE` disables the lock. `0` wait
//! means try once.

use std::fs::{File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::time::{Duration, Instant};

/// One held lock; dropping the file releases the flock.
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

/// Acquire the exclusive lock at `path`, waiting at most `wait`.
pub async fn acquire(path: &str, wait: Duration) -> Result<GpuLockGuard, GpuLockError> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| GpuLockError::Io(format!("open {path}: {e}")))?;
    let fd = file.as_raw_fd();
    let started = Instant::now();
    loop {
        // SAFETY: `fd` is a valid descriptor owned by `file` for this call.
        let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return Ok(GpuLockGuard { _file: file });
        }
        let err = std::io::Error::last_os_error();
        let would_block = matches!(
            err.raw_os_error(),
            Some(code) if code == libc::EWOULDBLOCK || code == libc::EAGAIN
        );
        if !would_block {
            return Err(GpuLockError::Io(format!("flock {path}: {err}")));
        }
        if started.elapsed() >= wait {
            return Err(GpuLockError::Busy(wait));
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}
