#!/bin/sh
set -eu
: "${PY:?Set PY to the pinned Python interpreter}"
: "${1:?Pass the asset folder}"
: "${2:?Pass a fresh output path}"
export NTHREADS=2 KL_MODEL=qwen HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1
mkdir "$2"
for process in 0 1 2 3
do
    /bin/sh local.sh -B integrated/benchmark.py "$1" "$process" "$2"
done
