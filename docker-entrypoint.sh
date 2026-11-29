#!/bin/sh
set -e

mkdir -p "${CLEANFLIX_DATA_DIR:-/data}/cache/hf" \
         "${CLEANFLIX_DATA_DIR:-/data}/cache/xdg" \
         "${CLEANFLIX_DATA_DIR:-/data}/cache/home" \
         "${CLEANFLIX_WORK_DIR:-/scratch}"

if [ -f /ssh-src/id_ed25519 ]; then
  mkdir -p /tmp/ssh
  install -m 600 /ssh-src/id_ed25519 /tmp/ssh/id_ed25519
  export CLEANFLIX_SSH_KEY_PATH=/tmp/ssh/id_ed25519
fi

if [ -f /ssh-src/known_hosts ]; then
  mkdir -p /tmp/ssh
  install -m 644 /ssh-src/known_hosts /tmp/ssh/known_hosts
  export CLEANFLIX_SSH_KNOWN_HOSTS_PATH=/tmp/ssh/known_hosts
fi

exec "$@"
