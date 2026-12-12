#!/bin/bash
set -eu
root="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$root/ort118:$root/vendor:$root"
export OPENBLAS_NUM_THREADS=1
exec "$HOME/miniforge3/envs/rlgym310/bin/python" -u -B -m pie_go2.go2 "$@"
