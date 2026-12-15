#!/usr/bin/env bash
# Run from any directory. The runner writes a fresh, self-contained evidence directory.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -B scripts/validate_cuda.py "$@"
