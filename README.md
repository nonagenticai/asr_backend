# asr-backend

Speech-to-text inference service for Apple Silicon (`asr-backend-rs`, Rust).
Whisper runs through whisper.cpp on Metal; the service is a launchd unit on
mini2 (`:9201`, reached in-cluster as `asr.test`).

| | |
|---|---|
| Engine | whisper.cpp via `whisper-rs` (Metal) |
| Model | whisper.cpp GGUF (`ASR_MODEL_PATH`; deployed: `ggml-large-v3-turbo-q5_0`) |
| Port | `9201` (`ASR_BIND_ADDR`) |
| Auth | Licence token (`Authorization: Bearer …` or `X-Tenant-Id: Bearer …`) + optional app-key entitlement gate |
| Host | launchd `com.nonagentic.asr-backend` on mini2 |
| Deploy | GitHub Release `server-latest` arm64 binary, pulled by `com.nonagentic.asr-deploy` on mini2 |

## API

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/transcribe` | w2v contract: multipart `file` + optional `language`, `prompt`, `word_timestamps` (default true), `return_srt`; returns `TranscriptionResponse` |
| `POST` | `/transcribe` | alias of `/api/transcribe` |
| `POST` | `/v1/audio/transcriptions` | OpenAI shape: `file` + `model` (ignored) + `language`, `prompt`, `response_format` (`json` default, `text`, `verbose_json`, `srt`) |
| `GET` | `/models`, `/api/models` | loaded model + available size names |
| `POST` | `/v1/jobs` | async transcription: `{"kind":"transcription","input":{...same fields, audio in audio_base64...}}` → `202 {"id","kind","status":"queued"}` |
| `GET` | `/v1/jobs/{id}` | status + stored `result` `{status, content_type, body_base64}`; tenant-scoped; unknown/foreign/expired → `404` |
| `DELETE` | `/v1/jobs/{id}` | cancel a queued job or abort a running decode; tenant-scoped |
| `GET` | `/health`, `/health/live`, `/health/ready` | liveness/readiness (200 once the model is loaded, before the listener binds) |
| `GET` | `/metrics` | Prometheus exposition (unauthenticated for the scraper) |

Errors use the shared envelope `{"error":{"code","message","status","request_id","timestamp"}}`
with `X-Request-ID`. The GPU-admission refusal is the w2v contract
`503 {"error":"gpu_busy","lane":"transcribe","retry_after":N}` + `Retry-After`.

## GPU admission, timeout and GPU lock

- **Admission lane `transcribe`** (`admission.rs`, w2v_common parity): at most
  `GPU_LANE_TRANSCRIBE_MAX_ACTIVE` (default 1) decodes run at once, at most
  `GPU_LANE_TRANSCRIBE_MAX_WAITING` (default 8) queue in arrival order, and a
  waiter gives up after `GPU_LANE_TRANSCRIBE_MAX_WAIT_S` (default 60). Full
  queue / expired wait → `503 gpu_busy` + `Retry-After`; the gate never emits
  429. A client that disconnects while queued never decodes. Metrics:
  `gpu_admission_active|waiting|rejected_total|wait_seconds|service_seconds`
  labelled `lane="transcribe"`.
- **Request ceiling** `ASR_REQUEST_TIMEOUT_SECS` (default 480): bounds the
  whole request from entry (decode + queue + GPU-lock wait + decode); timeout
  or disconnect sets the abort flag the decode polls and answers `504 TIMEOUT`.
- **Shared mini2 GPU lock** `GPU_LOCK_FILE` (e.g. `/tmp/mini2-gpu.lock`):
  exclusive `flock` shared with the other Metal services; `GPU_LOCK_WAIT_SECS`
  (default 60) bounds the wait. Metrics `asr_gpu_lock_*`. The admission slot
  and the lock are held until the blocking decode really returns, not until
  the awaiting handler future is dropped.
- **Async jobs** (`JOBS_DATABASE_URL`; unset disables the surface): Postgres
  table `async_job`, single worker guarded by a session advisory lock,
  `JOBS_TIMEOUT_ASR_SECS` (default `ASR_REQUEST_TIMEOUT_SECS`),
  `JOBS_RETENTION_SECS` (default 3600), `ASYNC_JOBS_KINDS` (default
  `transcription`). Metrics `asr_async_*`.

## Configuration

Every knob is environment-driven; defaults are baked into the binary.
Production values are rendered into `~/.config/asr-backend/env` on mini2 from
the `external-services/asr-backend-env` ConfigMap (+ the launchd secret).

| Var | Default | Purpose |
|---|---|---|
| `ASR_MODEL_PATH` | required (GGUF path) | whisper.cpp checkpoint (`ASR_MODEL` is a legacy fallback name) |
| `ASR_BIND_ADDR` | `0.0.0.0:9201` | listen address |
| `ASR_N_THREADS` | `4` | whisper.cpp CPU threads |
| `ASR_MAX_AUDIO_BYTES` | `104857600` | upload cap; enforced on decoded audio for both multipart and `/v1/jobs` (413) |
| `ASR_REQUEST_TIMEOUT_SECS` | `480` | server-side request ceiling |
| `SERVICE_NAME` / `ASR_SERVICE_NAME` | `asr-backend` | `/health` identity (`ASR_SERVICE_NAME` wins) |
| `VERSION` / `ASR_VERSION` | `0.1.0` | `/health` identity (`ASR_VERSION` wins) |
| `ASR_DEVICE` | `metal` | `/health` identity |
| `ENVIRONMENT` | `production` | `production` requires `CORS_ORIGINS` (refuses to boot without it) |
| `CORS_ORIGINS` | empty | comma-separated browser origins allowed by CORS (credentials allowed, any method/header, exposes `X-Request-ID` and `X-Processing-Time`); preflight `OPTIONS` is answered before auth |
| `ASR_LANGUAGE_DEFAULT` | empty | language used when a request omits `language` (empty = autodetect) |
| `ENABLE_AUTH` | `true` | require a licence token; `true` with no `LICENSE_INTROSPECT_URL` refuses to boot |
| `LICENSE_INTROSPECT_URL` | — | `POST /license/introspect` |
| `AUTH_DELEGATING_SUBJECTS` | empty | service accounts allowed to stamp `X-Effective-Tenant-Id` (must be a non-nil UUID) |
| `W2V_LICENSE_GATE_ENABLED` | `false` | arm the app-key entitlement gate (402 `license_<state>` / 503 `license_unavailable`) |
| `W2V_LICENSE_GATE_APP_KEYS` | `w2v` | accepted app keys |
| `W2V_LICENSE_GATE_TOKEN_APP_KEYS` | empty | app keys a caller's own live token self-entitles for |
| `W2V_LICENSES_URL` | derived from introspect URL | licences base for `/licenses/active` |
| `GPU_LANE_TRANSCRIBE_MAX_ACTIVE` / `_MAX_WAITING` / `_MAX_WAIT_S` / `_SEED_S` | `1` / `8` / `60` / `10` | admission lane (`_SEED_S` is the initial service-time EWMA used for `Retry-After`) |
| `GPU_LOCK_FILE` | unset | shared mini2 GPU lock path |
| `GPU_LOCK_WAIT_SECS` | `60` | lock wait ceiling |
| `JOBS_DATABASE_URL` | unset | this service's own Postgres DB (async jobs) |
| `JOBS_TIMEOUT_ASR_SECS` | `ASR_REQUEST_TIMEOUT_SECS` | job deadline (outer timer adds a 30 s grace) |
| `JOBS_RETENTION_SECS` | `3600` | finished-job row retention |
| `JOBS_MAX_QUEUED_PER_TENANT` | `16` | queued + running jobs one tenant may hold; over the cap `POST /v1/jobs` answers `429 jobs_queue_full` (0 disables) |
| `JOBS_MAX_QUEUED_GLOBAL` | `64` | queued jobs across all tenants; same `429 jobs_queue_full` (0 disables) |
| `ASYNC_JOBS_KINDS` | `transcription` | enabled job kinds |
| `METERING_REDIS_URL` | unset | cost-bus Redis (fire-and-forget XADD to `billing:costs`) |
| `METERING_STREAM` | `billing:costs` | stream override |
| `LOG_LEVEL` | `info` | tracing filter when `RUST_LOG` is unset (`RUST_LOG` wins) |

Every response carries `X-Request-ID` (the inbound header echoed, else a fresh
uuid7; an error envelope's `request_id` is the same id), and non-probe
responses carry `X-Processing-Time`. `POST /v1/jobs` validates `input` at
enqueue (valid `audio_base64`, decoded size ≤ `ASR_MAX_AUDIO_BYTES`: 400/413
before any row is stored) and enforces the two queue caps in one transaction.

`ASR_VAD_ENABLED` was removed on 2026-11-14 and voice-activity detection is not
implemented — no VAD is the design, not a gap.

## Auth and metering

Requests need a licence token. With `W2V_LICENSE_GATE_ENABLED=true` the tenant
must additionally hold an active licence for one of the accepted app keys.
The tenant must be a real non-nil UUID (malformed/nil is refused before any
decode). Every successful transcription emits one cost event on the Redis
stream (`service_key=w2v-asr`, `provider=mlx-whisper`, `tenant_id`,
`license_id`, `subject_id`, `event_key`, `project_id`, `model`, `latency_ms`,
`timestamp`); cost events are emitted only after the outcome is final (for a
job: after the row is stored `succeeded`).

## Local development

```bash
cd rust/asr-backend-rs
cargo fmt --check
cargo clippy --locked --all-targets --no-default-features -- -D warnings
cargo test --locked --no-default-features    # needs Postgres 19 via JOBS_TEST_DATABASE_URL for DB tests
cargo build --release --locked               # on macOS arm64 with the default `metal` feature
```

`metal` is a default feature; Linux CI builds `--no-default-features` (CPU
whisper.cpp). The `whisper-rs` dependency is pinned to the org mirror
`github.com/nonagenticai/whisper-rs` (`fix/abort-callback-trampoline`,
rev `a430c8de`) because crates.io 0.16.0's `set_abort_callback_safe` is unsound;
tracked in issue #20 until a crates.io release carries the fix.

## Production deploy

- `server-build.yml` builds the arm64 release on every push to `main` and
  publishes the rolling GitHub Release `server-latest` with release assets
  `asr-backend-rs` + `SHA256SUMS` (workflow artifact
  `asr-backend-rs-darwin-arm64`).
- On mini2, launchd `com.nonagentic.asr-deploy` (gitops host-config) polls the
  release, verifies the checksum, keeps the previous binary as
  `asr-backend-rs.prev` (ignored by git), atomically swaps
  `~/Movies/asr_backend/asr-backend-rs`, and kickstarts
  `com.nonagentic.asr-backend`.
- Rollback: copy `asr-backend-rs.prev` over `asr-backend-rs` and
  `launchctl kickstart -k gui/$(id -u)/com.nonagentic.asr-backend`.
- Never leave backup binaries in the checkout under another name —
  `.gitignore` ignores `/asr-backend-rs*`; an untracked file freezes
  host-config-sync's repo deploy.

## License

Apache 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
