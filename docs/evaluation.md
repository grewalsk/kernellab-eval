[KernelLab](../README.md) / Evaluation

<div align="center">

# KernelLab Eval

### Make the same LLM release decision with fewer evaluation calls.

[![Python 3.11+](../figures/badges/python.svg)](../pyproject.toml)
[![Standard library runtime](../figures/badges/runtime.svg)](../kernellab_eval/core.py)
[![DataDecide](../figures/badges/data.svg)](../kernellab_eval/data/README.md)

[**Quickstart**](#quickstart) · [**Explorer**](usage.md#checkpoint-explorer) · [**Live evaluation**](#live-evaluation) · [**Saved scores**](#saved-scores) · [**Experiments**](#experiments) · [**Reproduce**](reproduction.md)

</div>

**KernelLab Eval is a Python release gate for teams testing prompt changes and model checkpoints in CI.** It wraps your existing scorer and requests one batch at a time. It stops as soon as even a perfect finish would miss a required accuracy threshold. Passing versions still complete every test.

In the example below, the candidate needs **1,968** correct answers on BoolQ. After 2,800 questions it can reach at most **1,963**. That one calculation lets the runner skip **15,327 of 18,127** questions across the suite and explain the rejection.

<picture>
  <source media="(max-width: 640px)" srcset="../figures/checkpoint-replay-mobile.png"/>
  <img src="../figures/checkpoint-replay.png" alt="On BoolQ, the best reachable score drops from 1,973 to 1,963 against a minimum of 1,968. Across 1,008 runs, ordering by prior scores skips 43.5% of questions with all checkpoints and 4.9% with just the final pair." width="100%"/>
</picture>

## What the framework adds

| Stage | What you get |
|---|---|
| Before a run | [Replay past scores](#saved-scores) to see which test order would have avoided the most work. |
| During a run | [Request batches from your scorer](#live-evaluation) and stop inside a failing task. In a [60-decision replay](experiments.md#stopping-inside-a-task), batch checks saved another 11,567 questions compared with waiting for each task to finish. |
| After a run | Inspect the failing task, required score and best possible finish. Only a full approval can supply the next baseline. |

**History changes the order. It never decides the outcome.** With fixed binary results and a minimum accuracy for every task, the pass/fail decision matches a full run. A rejected candidate gets one conclusive reason. Run the whole suite if you need every regression.

In a [replay of 18,576 checkpoint decisions](experiments.md#training-checkpoints), ordering by prior scores skipped **43.53%** of questions. A simple BoolQ-first order skipped **43.44%**. On the final pair of checkpoints alone, the history-based saving fell to **4.92%**. Replay your own history to see whether early exits are worth adding to CI.

## Quickstart

Run the included example with Python 3.11 or newer. It uses saved scores and needs no packages, model weights or network access after cloning.

```sh
gh repo clone grewalsk/kernellab-eval
cd kernellab-eval
python3 -m kernellab_eval demo
```

The demo compares two checkpoints on five required tasks. The earlier checkpoint answered 2,033 of 3,270 BoolQ questions correctly. A two-percentage-point tolerance sets the minimum at 1,968.

| Questions scored | Correct so far | Still to score | Best possible | Decision |
|---:|---:|---:|---:|:---|
| 2,784 | 1,487 | 486 | 1,973 | Continue |
| 2,800 | 1,493 | 470 | 1,963 | Reject |

The first batch shown still leaves a path to passing. The candidate then misses 10 of the next 16 questions, putting the minimum out of reach. The remaining 470 BoolQ questions and four other tasks can be skipped.

To step through the batches yourself, open [`docs/explorer.html`](explorer.html) in a browser after cloning. Move back one batch or change the test order. The [explorer](usage.md#checkpoint-explorer) runs offline.

## Live evaluation

Put the gate **before** your model calls. Your callback runs inference only on the requested slice and returns the number correct. Here the callback uses a list so you can try it offline.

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

Run the [callback example](../examples/callback.py) with `python3 -m examples.callback`. The [Python guide](usage.md#python-callback) describes the return fields and when early stopping is valid.

## Saved scores

```sh
python3 -m kernellab_eval check examples/passing.jsonl
python3 -m kernellab_eval replay examples/reports.jsonl --profile examples/profile.jsonl --first boolq
```

`check` compares two reports and returns exit code `0` for approval, `1` for rejection and `2` for invalid input. `replay` compares test orders across a history of reports. Both read [local JSON Lines files](usage.md#score-files). Only a live callback can save inference work.

## Experiments

| Experiment | What was measured | What happened |
|:---|:---|:---|
| [Training checkpoints](experiments.md#training-checkpoints) | Questions needed to reproduce 18,576 decisions on saved scores | Ordering by prior scores skipped 43.53%. Starting with BoolQ skipped 43.44%. |
| [Late checkpoints](experiments.md#checkpoint-selection) | Each run starts again with a full baseline | The prior-score order skipped 21.73% in the last quarter and 4.92% on the final pair. |
| [Prompt edits](experiments.md#prompt-edits) | Combined CPU time for two edits in two local runs | Both edits failed the first alphabetical task. The full suite took 75.17 s and 43.97 s. Early stopping took 10.56 s and 5.91 s. |

The checkpoint policy is hypothetical. The prompt timings come from a small local experiment. Neither measures production serving latency or cost per request. Run the full evaluation when you need a breakdown of every failure.

```sh
python3 -m kernellab_eval benchmark
python3 -m unittest discover -s tests
python3 -m scripts.verify
```

[Command reference](usage.md) · [Methods and results](experiments.md) · [Reproduction guide](reproduction.md) · [AI2 DataDecide attribution](../kernellab_eval/data/README.md)
