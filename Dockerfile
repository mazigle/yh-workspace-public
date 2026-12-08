# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# DGX Spark (arm64 + Blackwell sm_121a) single-image model server.
#
# The image bakes the model in at build time and serves an OpenAI-compatible
# API at :8000 via vLLM. vLLM natively serves all three requested families:
#   * Qwen3-Omni   : Qwen/Qwen3-Omni-30B-A3B-Instruct   (--omni added at runtime)
#   * Qwen3-ASR    : Qwen/Qwen3-ASR-0.6B | Qwen/Qwen3-ASR-1.7B
#   * OpenAI Whisper: openai/whisper-tiny .. openai/whisper-large-v3-turbo
#
# Build (model name comes in as ARG):
#   docker build --build-arg MODEL_ID=Qwen/Qwen3-0.6B -t vllm-model .
#   # gated/private models only:
#   docker build --build-arg MODEL_ID=... --secret id=hf_token,src=$HOME/.hf_token -t vllm-model .
#
# Run:
#   docker run --gpus all --ipc=host -p 8000:8000 vllm-model
#
# Light test models (<=1B): Qwen/Qwen3-0.6B (text), openai/whisper-tiny (asr),
#                           Qwen/Qwen3-ASR-0.6B (asr).
# ---------------------------------------------------------------------------

# Official vLLM image publishes an arm64 variant, auto-selected when building
# on the Spark. Bump the version together with the vllm[audio] pin below.
FROM vllm/vllm-openai:v0.34.0

# ffmpeg: audio decode (mp3/m4a/etc.) for whisper / qwen3-asr / qwen3-omni.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Audio extra (librosa/soundfile) + hf_transfer for fast downloads.
# Keep the version in lockstep with the base image.
RUN uv pip install --system "vllm[audio]==0.34.0" hf_transfer

ENV HF_HUB_ENABLE_HF_TRANSFER=1

# Model to bake into the image. Override with --build-arg MODEL_ID=...
ARG MODEL_ID=Qwen/Qwen3-0.6B
ENV MODEL_ID=${MODEL_ID}

# Download the model once, at build time, into a local dir vLLM can load from.
# Optional token for gated/private repos via --secret id=hf_token (skipped if absent).
RUN --mount=type=secret,id=hf_token \
    if [ -s /run/secrets/hf_token ]; then export HF_TOKEN="$(cat /run/secrets/hf_token)"; fi; \
    hf download "${MODEL_ID}" --local-dir "/models/${MODEL_ID}"

COPY --chmod=0755 <<'EOF' /usr/local/bin/entrypoint.sh
#!/usr/bin/env bash
set -euo pipefail
model="${MODEL_ID:?MODEL_ID is not set}"
path="/models/${model}"
[ -d "$path" ] || path="$model"          # fall back to HF Hub if not baked in
args=(--host 0.0.0.0 --port "${PORT:-8000}")
case "$model" in
  *[Oo]mni*) args+=(--omni) ;;           # full multimodal pipeline for Qwen3-Omni
esac
exec vllm serve "$path" "${args[@]}" "$@"
EOF

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]

