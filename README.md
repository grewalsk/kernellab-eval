<div align="center">

# KernelLab Eval

### Stop a model or prompt evaluation when a required test can’t pass.

[![Python 3.11+](figures/badges/python.svg)](pyproject.toml)
[![Standard library runtime](figures/badges/runtime.svg)](kernellab_eval/core.py)
[![DataDecide](figures/badges/data.svg)](kernellab_eval/data/README.md)

[**Quickstart**](#quickstart) · [**Explorer**](docs/usage.md#checkpoint-explorer) · [**Live evaluation**](#live-evaluation) · [**Saved scores**](#saved-scores) · [**Experiments**](#experiments) · [**Reproduce**](docs/reproduction.md)

<br/>

<picture>
  <source media="(max-width: 640px)" srcset="figures/checkpoint-replay-mobile.png"/>
  <img src="figures/checkpoint-replay.png" alt="On BoolQ, the best reachable score drops from 1,973 to 1,963 against a minimum of 1,968. Across 1,008 runs, ordering by prior scores skips 43.5% of questions with all checkpoints and 4.9% with just the final pair." width="100%"/>
</picture>

</div>

## Quickstart

Run the included example with Python 3.11 or newer. It uses saved scores and needs no packages, model weights or network access after cloning.

```sh
gh repo clone grewalsk/kernellab-eval
cd kernellab-eval
python3 -m kernellab_eval demo
```

The previous checkpoint got 2,033 of 3,270 BoolQ questions right. Allowing a drop of two percentage points means the next one needs **1,968** correct.

| Questions scored | Correct so far | Still to score | Best possible | Decision |
|---:|---:|---:|---:|:---|
| 2,784 | 1,487 | 486 | 1,973 | Continue |
| 2,800 | 1,493 | 470 | 1,963 | Reject |

Even a perfect finish would leave the candidate five answers short. The evaluator can stop here and skip the remaining 470 questions plus four other tasks. **Every approval still runs the full suite.**

To step through the batches yourself, open [§docs/explorer.html§](docs/explorer.html) in a browser after cloning. Move back one batch or change the test order. The [explorer](docs/usage.md#checkpoint-explorer) runs offline.

## Live evaluation

Use this when every task has to pass and one reason is enough to reject a change. Your callback runs inference on the requested slice and returns the number correct.

```python
from kernellab_eval import evaluate_release

baseline = {"routing": (9, 10), "extraction": (90, 100)}
answers = {"routing": [0, 0] + [1] * 8, "extraction": [1] * 95 + [0] * 5}

def score(task, start, stop):
    return sum(answers[task][start:stop])

decision = evaluate_release(baseline, score, width=2, drop_points=2)
print(decision["approved"], decision["ran"], decision["skipped"])
# False 2 108
```

The first two routing errors make 9 out of 10 unreachable. The callback never receives an extraction request. Replace the toy answers with your scorer and keep the same examples, order and scoring rules for both versions.

Run the [callback example](examples/callback.py) with `python3 -m examples.callback`. The [Python guide](docs/usage.md#python-callback) describes the return fields and when early stopping is valid.

## Saved scores

```sh
python3 -m kernellab_eval check examples/passing.jsonl
python3 -m kernellab_eval replay examples/reports.jsonl --profile examples/profile.jsonl --first boolq
```

`check` compares two reports and returns exit code `0` for approval, `1` for rejection and `2` for invalid input. `replay` compares test orders across a history of reports. Both read [local JSON Lines files](docs/usage.md#score-files). Only a live callback can save inference work.

## Experiments

| Experiment | What was measured | What happened |
|:---|:---|:---|
| [Training checkpoints](docs/experiments.md#training-checkpoints) | Questions needed to reproduce 18,576 decisions on saved scores | Ordering by prior scores skipped 43.53%. Starting with BoolQ skipped 43.44%. |
| [Late checkpoints](docs/experiments.md#checkpoint-selection) | Each run starts again with a full baseline | The prior-score order skipped 21.73% in the last quarter and 4.92% on the final pair. |
| [Prompt edits](docs/experiments.md#prompt-edits) | Combined CPU time for two edits in two local runs | Both edits failed the first alphabetical task. The full suite took 75.17 s and 43.97 s. Early stopping took 10.56 s and 5.91 s. |

The checkpoint policy is hypothetical. The prompt timings come from a small local experiment. Neither measures production serving latency or cost per request. Run the full evaluation when you need a breakdown of every failure.

```sh
python3 -m kernellab_eval benchmark
python3 -m unittest discover -s tests
python3 -m scripts.verify
```

[Command reference](docs/usage.md) · [Methods and results](docs/experiments.md) · [Reproduction guide](docs/reproduction.md) · [AI2 DataDecide attribution](kernellab_eval/data/README.md)
