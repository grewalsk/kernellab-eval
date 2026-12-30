#!/bin/sh
set -eu
: "${PY:?Set PY to the installed lm-eval environment}"
: "${1:?Specify local assets}"
: "${2:?Specify a new output directory}"
mkdir "$2"
export NTHREADS=2 KL_MODEL=qwen HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1
for proc in 0 1 2
do
    /bin/sh local.sh -B prompt_ci/execute.py "$1" "$proc" "$2"
done
