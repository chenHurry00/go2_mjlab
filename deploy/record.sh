#!/bin/bash
set -e
cd "$(dirname "$0")"
DEFAULT_SECONDS=30
session=pie-bag
log="records/latest.log"
active() { tmux has-session -t "=$session" 2>/dev/null; }

case "${1:-}" in
  start)
    if active; then
      echo "Already recording"
      tail -n 2 "$log"
      exit 1
    fi
    label="${2:-run}"
    seconds="${3-$DEFAULT_SECONDS}"
    [[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Use letters, digits, _ or -"; exit 1; }
    [[ "$seconds" =~ ^[1-9][0-9]*$ ]] || { echo "Seconds must be a positive integer"; exit 2; }
    mkdir -p "records"
    path="records/$(date +%Y%m%d_%H%M%S)_$label"
    : > "$log"
    tmux new-session -d -s "$session" -c "$PWD" "exec bash record.sh run '$path' '$seconds' > '$log' 2>&1"
    for ((i=0; i<100; i++)); do
      if grep -q '^RECORDING ' "$log"; then
        grep '^RECORDING ' "$log"
        exit 0
      fi
      active || break
      sleep .1
    done
    tail "$log"
    exit 1
    ;;
  run)
    source "/opt/ros/humble/setup.bash"
    export OPENBLAS_NUM_THREADS=1
    exec /usr/bin/python3 -u -B -m pie_go2.record "$2" "$3"
    ;;
  status)
    if active; then echo "Running"; else echo "Stopped"; fi
    if [[ -f "$log" ]]; then tail -n 3 "$log"; fi
    ;;
  stop)
    if ! active; then echo "Already stopped"; exit 0; fi
    tmux send-keys -t "=$session:" C-c
    for ((i=0; i<100; i++)); do
      active || break
      sleep .1
    done
    tail -n 3 "$log"
    grep -q '^SAVED ' "$log"
    ;;
  *)
    echo "Usage: bash record.sh start [label] [seconds] | status | stop (default ${DEFAULT_SECONDS}s)"
    exit 2
    ;;
esac
