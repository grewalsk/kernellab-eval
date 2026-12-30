#!/bin/sh
# Use a single torch OpenMP library on Apple Silicon. Run from project root.
set -eu
PY="${PY:?Set PY to the interpreter in your isolated environment}"
export OMP_PREFIX="$("$PY" -c "import importlib.util;from pathlib import Path;print(Path(importlib.util.find_spec('torch').origin).parent)")"
export DYLD_LIBRARY_PATH="$OMP_PREFIX/lib"
export OMP_NUM_THREADS="${NTHREADS:-1}" VECLIB_MAXIMUM_THREADS="${NTHREADS:-1}" MKL_NUM_THREADS="${NTHREADS:-1}" OPENBLAS_NUM_THREADS="${NTHREADS:-1}"
export TOKENIZERS_PARALLELISM=false TORCHINDUCTOR_COMPILE_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$PWD/.inductor}"
exec "$PY" "$@"
