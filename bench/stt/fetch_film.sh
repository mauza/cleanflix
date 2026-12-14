#!/usr/bin/env bash
# Pull one film's speech audio (CleanFlix's own mix) and English subtitles from the media server, in one read.
# usage: fetch_film.sh NAME "/mnt/user/Media/Movies/.../film.mkv" AUDIO_STREAM SUBS
#   SUBS: an embedded subtitle stream index, or a sidecar .srt path on the server
set -euo pipefail
name=$1 src=$2 audio=$3 subs=$4
out=~/.cache/cleanflix-stt-bench/films/$name
mkdir -p "$out"
speech=(-map "0:$audio" -af "pan=mono|c0=0.8*FC+0.1*FL+0.1*FR" -ar 16000 -c:a pcm_s16le "$out/speech.wav")
if [[ $subs =~ ^[0-9]+$ ]]; then
  ffmpeg -y -v error -i "sftp://root@10.11.8.50$src" -map "0:$subs" -c:s srt "$out/subs.srt" "${speech[@]}" </dev/null
else
  scp -q "unraid:$subs" "$out/subs.srt"
  ffmpeg -y -v error -i "sftp://root@10.11.8.50$src" "${speech[@]}" </dev/null
fi
echo "$name: $(du -h "$out/speech.wav" | cut -f1) speech, $(grep -c -- '-->' "$out/subs.srt") cues"
