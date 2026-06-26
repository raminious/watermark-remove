#!/usr/bin/env bash
# run.sh — launch one API worker per GPU (fp8). Each worker is pinned to a single
# card via CUDA_VISIBLE_DEVICES and listens on its own port.
#
#   ./run.sh            # 2 workers: GPU0->8001, GPU1->8002
#   GPUS=0 ./run.sh     # single worker on GPU0 (port 8001)
#   GPUS="0,1,2,3" ./run.sh
#
# Put nginx in front of the ports to load-balance (see README.md).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

GPUS="${GPUS:-0,1}"
BASE_PORT="${BASE_PORT:-8001}"
export QUANT="${QUANT:-fp8}"

pids=()
i=0
IFS=',' read -ra LIST <<< "$GPUS"
for gpu in "${LIST[@]}"; do
  port=$((BASE_PORT + i))
  echo ">> worker on GPU $gpu -> http://0.0.0.0:$port (QUANT=$QUANT)"
  CUDA_VISIBLE_DEVICES="$gpu" PORT="$port" "${PYTHON:-python}" server.py &
  pids+=($!)
  i=$((i + 1))
done

# Stop all workers together on Ctrl-C.
trap 'echo; echo "stopping..."; kill "${pids[@]}" 2>/dev/null || true' INT TERM
wait
