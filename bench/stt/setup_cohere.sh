#!/usr/bin/env bash
set -euo pipefail

env_dir="$HOME/.cache/cleanflix-stt-bench/envs/cohere"
mkdir -p "$env_dir"
export UV_CACHE_DIR="$env_dir/uv-cache"

venv="$env_dir/.venv"
if [[ ! -x "$venv/bin/python" ]]; then
    uv venv --python 3.11 "$venv"
fi

uv pip install --python "$venv/bin/python" \
    --index https://download.pytorch.org/whl/cu128 \
    'torch==2.11.0+cu128' 'torchaudio==2.11.0+cu128'
uv pip install --python "$venv/bin/python" 'transformers[torch,audio]==5.27.0'
