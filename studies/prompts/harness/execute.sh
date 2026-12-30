#!/bin/sh
set -eu
: "${PY:?Supply the path to Python in the environment}"
: "${1:?Supply the directory of verified assets}"
: "${2:?Supply a new directory to create}"
export NTHREADS=2
mkdir "$2"
for p in 0 1 2; do
    /bin/sh local.sh -B harness/trial.py "$1" "$2" "$p"
done
