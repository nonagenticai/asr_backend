# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GPU admission lane `transcribe` (w2v_common parity): 1 active / 8 waiting / 60 s
  defaults via `GPU_LANE_TRANSCRIBE_*`, `503 gpu_busy` + `Retry-After`,
  `gpu_admission_*` metrics, dropped-waiter skip.
- Async transcription jobs (`POST/GET/DELETE /v1/jobs`, Postgres-backed) and an
  OpenAI-shaped `/v1/audio/transcriptions` route.
- Entitlement gate (`W2V_LICENSE_GATE_ENABLED`), GPU-lock and async-job metrics,
  failure/timeout/metering counters.
- Dedicated cost-event fields `event_key`, `license_id`, `subject_id`, `model`,
  `latency_ms`, `usage_extra`.

### Changed
- Python parity restored: CORS from `CORS_ORIGINS` (production refuses to boot
  without it; preflight `OPTIONS` answered before auth), `ASR_LANGUAGE_DEFAULT`
  default language, `LOG_LEVEL` tracing fallback, `SERVICE_NAME` / `VERSION` /
  `ENVIRONMENT` env names, `X-Request-ID` on every response (the error
  envelope reuses it) and `X-Processing-Time` on non-probe responses.
- Async job queue hardening: enqueue-time validation of `audio_base64` and
  decoded size (400/413 before storing), env-tunable caps
  `JOBS_MAX_QUEUED_PER_TENANT` (16) and `JOBS_MAX_QUEUED_GLOBAL` (64) checked
  atomically with the insert (`429 jobs_queue_full` + `Retry-After`), and the
  audio decode now runs inside the `ASR_REQUEST_TIMEOUT_SECS` deadline.
- Authentication happens before `POST /v1/jobs` reads its body; tenant must be a
  non-nil UUID; `X-Effective-Tenant-Id` is validated.
- Job worker is single-instance (Postgres advisory lock), closes the cancel
  window, cleans up on a timer, returns 404 for unknown/foreign jobs, and
  records metrics/metering only after a stored `succeeded` outcome.
- Request deadline starts at entry and the admission slot + GPU lock are held
  until the blocking decode returns.
- `whisper-rs` pinned to the org mirror `nonagenticai/whisper-rs`
  (`fix/abort-callback-trampoline`, rev `a430c8de`).
- `server-build.yml` builds on every `main` push and publishes the rolling
  `server-latest` release (assets `asr-backend-rs` + `SHA256SUMS`); mini2
  auto-deploys it.

### Removed
- The Python implementation (`src/`, `tests/`, `pyproject.toml`, `uv.lock`) and
  the Python CI job; `start.sh` now fails loudly if the Rust binary or model is
  missing.
