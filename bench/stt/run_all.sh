#!/usr/bin/env bash
# Run bake-off arms over films on the GPU, one at a time, sampling peak VRAM with nvidia-smi.
# usage: run_all.sh "film1 film2" "arm1 arm2" [RUN_SUFFIX]
#   writes ~/.cache/cleanflix-stt-bench/out/<film>/<arm><suffix>.json and logs/<film>-<arm><suffix>.log
set -uo pipefail
films=$1 arms=$2 suffix=${3:-}
B=$(cd "$(dirname "$0")" && pwd)
C=~/.cache/cleanflix-stt-bench
CF=/home/mauza/Projects/cleanflix/.venv/bin/python
mkdir -p "$C/logs"

cmd_for() {  # arm -> python + script + extra args
  case $1 in
    whisper_prod) echo "$CF $B/run_whisper.py --production" ;;
    whisper_chunks) echo "$CF $B/run_whisper.py" ;;
    whisper_v3) echo "$CF $B/run_whisper.py --model large-v3 --compute-type float16" ;;
    cohere_nano) echo "$C/envs/cohere/.venv/bin/python $B/run_cohere.py --model nano" ;;
    granite_b4) echo "$C/envs/granite/.venv/bin/python $B/run_granite.py --beams 4" ;;
    parakeet_unified) echo "$C/envs/parakeet/.venv/bin/python $B/run_parakeet.py --model unified" ;;
    *) echo "$C/envs/$1/.venv/bin/python $B/run_$1.py" ;;
  esac
}

for film in $films; do
  F=$C/films/$film
  mkdir -p "$C/out/$film"
  for arm in $arms; do
    out=$C/out/$film/$arm$suffix.json log=$C/logs/$film-$arm$suffix.log
    base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$log.vram" &
    smi=$!
    start=$(date +%s)
    # shellcheck disable=SC2046
    (cd /home/mauza/Projects/cleanflix && $(cmd_for "$arm") --wav "$F/speech.wav" --chunks "$F/chunks.json" \
      --out "$out" --device cuda) > "$log" 2>&1
    rc=$?
    kill $smi
    peak=$(sort -n "$log.vram" | tail -1)
    echo "$film $arm$suffix rc=$rc $(( $(date +%s) - start ))s peak_vram_delta=$((peak - base))MiB"
    if [[ $rc -eq 0 ]]; then
      jq --argjson d $((peak - base)) '.smi_peak_vram_mb = $d' "$out" > "$out.tmp" && mv "$out.tmp" "$out"
    fi
  done
done
