#!/bin/bash
# Start ASR Backend service (Rust asr-backend-rs, whisper.cpp on Metal).
set -euo pipefail

cd "$(dirname "$0")"

PORT="${ASR_PORT:-9201}"

# Source synced env file if present (populated by host-config-sync from gitops).
# Prefer the user-writable XDG path (no sudo needed on mini2); fall back to
# /etc/ for backwards-compat with hosts that have privileged provisioning.
ENV_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/asr-backend/env"
if [ ! -f "$ENV_FILE" ] && [ -f /etc/asr-backend/env ]; then
  ENV_FILE=/etc/asr-backend/env
fi
if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$ENV_FILE"
  set +a
fi

# Kill any existing instance on the port
lsof -ti :"${PORT}" | xargs kill -9 2>/dev/null || true
sleep 1

# Rust implementation (whisper-rs + whisper.cpp on Metal). The binary is
# PREBUILT on an arm64 runner and deployed by com.nonagentic.asr-deploy
# (release server-latest -> ~/Movies/asr_backend/asr-backend-rs). The Python
# implementation was retired 2026-12-26; fail loudly when the binary or its
# checkpoint is missing so launchd's restart loop makes the fault visible.
BIN="${ASR_RS_BIN:-$(pwd)/asr-backend-rs}"
MODEL="${ASR_MODEL_PATH:-$HOME/models/whisper/ggml-large-v3-turbo-q5_0.bin}"
if [ ! -x "$BIN" ]; then
  echo "ASR Backend: binary not found or not executable at $BIN — deploy the arm64 build (com.nonagentic.asr-deploy)" >&2
  exit 1
fi
if [ ! -f "$MODEL" ]; then
  echo "ASR Backend: model checkpoint not found at $MODEL (set ASR_MODEL_PATH)" >&2
  exit 1
fi
export ASR_MODEL_PATH="$MODEL"
export ASR_BIND_ADDR="${ASR_BIND_ADDR:-0.0.0.0:${PORT}}"
echo "Starting ASR Backend (rust) on ${ASR_BIND_ADDR} model=${MODEL}..."
exec "$BIN"
