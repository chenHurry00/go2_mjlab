#!/bin/bash
set -eu
root="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$root/ort118:$root/vendor:$root"
export OPENBLAS_NUM_THREADS=1
exec 9>"$root/deploy.lock"
flock -n 9 || exit 1
exec timeout 1840 "$HOME/miniforge3/envs/rlgym310/bin/python" -B -m pie_go2.shadow "$@"
