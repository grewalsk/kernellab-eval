[KernelLab Eval](evaluation.md) / Reproduction

# Reproducing the examples

Run the commands from the repository root unless a step changes directory. The first section works offline with the standard library. The remaining sections are optional.

## Check the saved results

```sh
python3 -m unittest discover -s tests
python3 -m scripts.verify
```

The unit tests compare the stopping rule to exact rational arithmetic on 9,216 small cases. They also cover invalid inputs, ties, final partial batches, errors from the scorer, baseline changes and command exit codes.

The verification script checks the current package against the original analyses in [studies](../studies). It reads the saved prompt logs, checks the recorded scorer output, recomputes decisions for the two batch histories, compares the larger checkpoint runs by digest and regenerates the offline explorer in memory. Each digest covers the baseline, candidate and complete list of failures at each step. A mismatch raises an error. To rerun the independent token scorer, use the optional prompt instructions below.

| Result | Contents |
|---|---|
| [checkpoints.json](../results/checkpoints.json) | Total work, first failures, threshold controls and breakdowns |
| [trajectories.json](../results/trajectories.json) | One decision digest and work totals per training run |
| [windows.json](../results/windows.json) | Fresh baselines, later checkpoints and alternative scoring fields |
| [batches.json](../results/batches.json) · [batch-decisions.json](../results/batch-decisions.json) | Task orders, work, failure bounds and complete references |
| [Prompt logs](../studies/prompts/prompt_ci/numbers.json) · [Repeat](../studies/prompts/replication/numbers.json) | Timings and checks for two edited prompts and the control |

## Rebuild the checkpoint data

This step reads about 1.5 GB from two [pinned AI2 sources](../kernellab_eval/data/README.md). It requires `curl` with HTTPS and byte-range support, Python and PyArrow. A cache is reused after each file passes its hash check.

```sh
python3.12 -m venv .venv-data
.venv-data/bin/python -m pip install pyarrow==24.0.0
.venv-data/bin/python scripts/rebuild_data.py --cache ./cache
```

The script reads three seeds of the DCLM-Baseline 150M archive, recovers counts from the published training tables and reconciles the overlapping records. It runs the original analyses in a temporary directory and compares both package files and all five checkpoint result files to the tracked copies. It leaves the checkout untouched apart from the ignored cache and environment.

The [task protocol](../studies/checkpoints/scale/protocol.md), [late-window protocol](../studies/checkpoints/scale/robustness.md) and [batch protocol](../studies/checkpoints/replication/protocol.md) document the selection rules. The item archive has one final positive step per seed outside the matched task-level rows. The studies retain each source's own steps.

## Rerun the CPU prompt study

The saved run used Python 3.12 on Apple Silicon. The commands below use a POSIX shell, `curl` and the [recorded environment](../studies/prompts/integrated/packages.txt). The package list reflects this machine. Other platforms may need different wheels. Allow several GB for dependencies and model files.

```sh
python3.12 -m venv .venv-prompts
export PY="$PWD/.venv-prompts/bin/python"
"$PY" -m pip install -r studies/prompts/integrated/packages.txt
export ASSETS="$PWD/cache/prompts"
export RUN="$(mktemp -d)"
cd studies/prompts
"$PY" fetch_assets.py "$ASSETS"
"$PY" harness/prepare_data.py "$ASSETS" --fetch
"$PY" integrated/panel.py "$ASSETS"
```

This retrieves the pinned [Qwen2.5 model and tokenizer](../studies/prompts/harness/qwen.json), the [SmolLM2 tokenizer](../studies/prompts/arc/assets.json) used in panel selection, six [MMLU-Redux files](../studies/prompts/harness/sources.json) and an [lm-eval wheel](../studies/prompts/harness/pin.json). The runner checks installed source files against the pinned wheel. Model execution is local. No question strings or model weights are checked into this repository.

**Recheck the original generations** from the same directory and shell.

```sh
KL_MODEL=qwen NTHREADS=2 /bin/sh local.sh -B prompt_ci/verify.py \
  "$ASSETS" prompt_ci/raw "$RUN/saved-oracle.json"
"$PY" prompt_ci/report.py prompt_ci/raw "$RUN/saved-oracle.json" > "$RUN/saved.json"
cmp "$RUN/saved.json" prompt_ci/numbers.json
```

The same commands also work with `replication/raw` as the input directory and `replication/numbers.json` as the reference. Choose new names for the two generated files.

The [independent scorer](../studies/prompts/harness/reference.py) decodes the saved token IDs and applies the original pinned filter methods. This checks every scored item without regenerating its text.

**Generate new answers and measure time** in the same shell. The launch script creates the output directory and requires a fresh path each time.

```sh
/bin/sh prompt_ci/launch.sh "$ASSETS" "$RUN/raw"
KL_MODEL=qwen NTHREADS=2 /bin/sh local.sh -B prompt_ci/verify.py \
  "$ASSETS" "$RUN/raw" "$RUN/oracle.json"
"$PY" prompt_ci/report.py "$RUN/raw" "$RUN/oracle.json" > "$RUN/numbers.json"
echo "$RUN/numbers.json"
cd ../..
```

The historical runner imports the archived [release function](../studies/prompts/release.py) to preserve its recorded source checks. `python3 -m scripts.verify` applies the current package to those decisions too. Compare the `facts` and `mismatches` fields. Expect timings to vary.

## Figures and software

```sh
python3.12 -m venv .venv-plots
.venv-plots/bin/python -m pip install matplotlib==3.11.2
.venv-plots/bin/python scripts/figures.py
```

[Figure code](../scripts/figures.py) reads the packaged batch counts, checkpoint windows and CPU results. Plotting guidance came from the Matplotlib skill in Kassis, Agarwal, He, Patel and Brueckner (2026), [Scientific Agent Skills](https://arxiv.org/abs/2609.00065).

[Back to the experiments](experiments.md) · [Command reference](usage.md)
