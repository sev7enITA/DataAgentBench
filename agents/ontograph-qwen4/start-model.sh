#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")"
if [ ! -s v3-inference.key ]; then
    python -c 'import secrets; print(secrets.token_urlsafe(32))' > v3-inference.key
fi
exec "${LLAMA_SERVER:-llama-server}" \
  --model models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --alias qwen4-35b-a3b-q4-k-m --host 127.0.0.1 --port 1236 \
  --ctx-size 98304 --parallel 8 --reasoning on --reasoning-budget 160 --reasoning-effort low \
  --jinja --flash-attn on --n-gpu-layers all --metrics --no-webui --no-slots \
  --api-key-file v3-inference.key --log-verbosity 2
