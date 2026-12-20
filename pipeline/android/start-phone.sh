#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/apple"
export SPATIAL_PHONE_CPU=1 SHARP_DEVICE=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MALLOC_ARENA_MAX=2
exec .venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8765
