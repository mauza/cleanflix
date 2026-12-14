#!/usr/bin/env bash
set -euo pipefail

env_dir="$HOME/.cache/cleanflix-stt-bench/envs/qwen3asr"
mkdir -p "$env_dir"
export UV_CACHE_DIR="$env_dir/uv-cache"
export UV_PYTHON_INSTALL_DIR="$env_dir/python"

if [[ ! -x "$env_dir/.venv/bin/python" ]]; then
    uv venv --python 3.12 "$env_dir/.venv"
fi
uv pip install --python "$env_dir/.venv/bin/python" \
    --index https://download.pytorch.org/whl/cu128 \
    'torch==2.9.1+cu128' 'qwen-asr==0.0.6'
