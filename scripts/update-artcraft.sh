#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${1:-}" = "--apply" ] && [ "$(id -u)" -ne 0 ]; then
  exec sudo python3 "${SCRIPT_DIR}/artcraft_updater.py" "$@"
fi
exec python3 "${SCRIPT_DIR}/artcraft_updater.py" "$@"
