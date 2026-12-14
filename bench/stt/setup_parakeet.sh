#!/usr/bin/env bash
set -euo pipefail

env_dir="$HOME/.cache/cleanflix-stt-bench/envs/parakeet"
mkdir -p "$env_dir"

if [[ ! -x "$env_dir/.venv/bin/python" ]]; then
    uv venv --python 3.12 "$env_dir/.venv"
fi

uv pip install --python "$env_dir/.venv/bin/python" \
    --extra-index-url 'https://download.pytorch.org/whl/cu132' \
    --index-strategy unsafe-best-match \
    'nemo-toolkit[asr,cu13]==3.0.0'
