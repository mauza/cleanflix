#!/usr/bin/env bash
set -euo pipefail

ENV_DIR="${HOME}/.cache/cleanflix-stt-bench/envs/granite"
VENV="${ENV_DIR}/.venv"

mkdir -p "${ENV_DIR}"
if [[ ! -x "${VENV}/bin/python" ]]; then
  uv venv --python 3.12 "${VENV}"
fi

# CUDA 12.8 wheels support RTX 5090 (Blackwell, sm_120) while remaining usable on CPU.
uv pip install --python "${VENV}/bin/python" \
  --index-url https://download.pytorch.org/whl/cu128 \
  "torch>=2.8" "torchaudio>=2.8"

uv pip install --python "${VENV}/bin/python" \
  "transformers>=5.8" \
  accelerate \
  soundfile \
  safetensors \
  huggingface_hub
