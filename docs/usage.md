[KernelLab Eval](evaluation.md) / Usage

# Using KernelLab Eval

Use the **Python callback** to avoid sending unnecessary inference requests. Use **check** to accept or reject a pair of existing reports. Use **replay** to estimate whether changing the order of a test suite would help.

All three apply the same rule. Each task has a fixed set of questions and one binary result per question. A candidate passes when its accuracy on **every** task stays within the allowed drop from the baseline. A gain on one task cannot compensate for a loss on another.

## Checkpoint explorer

Open [`docs/explorer.html`](explorer.html) from your local clone in a browser. The file includes all of its data. It makes no network requests and needs no server. From the repository root on macOS you can run `open docs/explorer.html`.

![Offline checkpoint explorer with the stopping bound and question counts by task](../figures/explorer.png)

1. The default example is step 2,500 from seed 15. Press **−** once under the equation to see why step 2,500 could still pass after 2,784 questions.
2. Press **+** to reveal the batch that takes the best possible score below 1,968.
3. Switch **Test order** to **Smallest first**. The same candidate fails on BoolQ after a total of 7,615 questions across four tasks.
4. Change the allowed drop or move through the other checkpoints. The last approved baseline can change with the threshold.

The slider only covers observed batches of the last task. The summary above it always shows the final decision. Use `python3 -m scripts.explorer` to rebuild the self-contained file from the packaged data.

## Python callback

The package runs directly from a clone. To import it from another project, install it in that project's environment with `python3 -m pip install /path/to/kernellab-eval`. This also installs the `kernellab-eval` command.

```python
from kernellab_eval import evaluate_release, historical_order

# Two complete reports that predate the candidate.
previous = {"short": (8, 10), "long": (15, 16)}
baseline = {"short": (8, 10), "long": (14, 16)}
order = historical_order([previous, baseline], drop_points=2)

# A stand-in for running a model on frozen question IDs.
outcomes = {"short": [1] * 8 + [0] * 2, "long": [1] * 14 + [0] * 2}

def run_batch(task, start, stop):
    return sum(outcomes[task][start:stop])

result = evaluate_release(
    baseline, run_batch, order=order, width=4, drop_points=2
)
if result["approved"]:
    baseline = result["next_baseline"]
else:
    print(result["reason"])
```

The callback receives a task name and half-open indices `[start, stop)`. Return a Python integer in `[0, stop - start]`. If a batch fails to run, raise an exception. Exceptions propagate to the caller. Treat a failed run as an error, never as a candidate score.

| Option | Default | Meaning |
|---|---|---|
| `order` | Smaller tasks first | Supply each task exactly once. Size ties break alphabetically. |
| `width` | `16` | Maximum questions requested per callback. The final batch may be smaller. |
| `drop_points` | `2` | Allowed loss on each task in whole percentage points, from 0 to 100. |
| `within_task` | `True` | With `False`, finish a failing task before skipping later tasks. |

`ran` and `skipped` count questions for this candidate only. `approved` is a Boolean. On approval, `next_baseline` contains every task's `(correct, total)` and `reason` is `None`. On rejection, `next_baseline` is `None` and `reason` gives a bound anyone can check.

```json
{
  "task": "boolq",
  "previous": 2033,
  "total": 3270,
  "seen": 2800,
  "correct": 1493,
  "required": 1968,
  "best_possible": 1963
}
```

The model, test set, logging and deployment decisions stay with the caller. The package never publishes a model, writes a baseline or cancels work already submitted elsewhere.

### Why the check works

For a task with `n` questions, `b` correct baseline answers and an allowed drop of `d` percentage points, the smallest passing count is

```text
required = max(0, b - floor(n × d / 100))
```

After seeing `s` questions with `c` correct, even a perfect finish gives at most `c + n - s`. The check rejects only if this is **strictly below** the required count. Equality is still a possible pass. Integer arithmetic keeps the boundary exact.

Keep the metric, question IDs, prompts for unaffected inputs, parser and generation settings fixed. Inference must yield the same score on each example regardless of which other tasks ran. If batching changes the outputs, preserve the original batch composition. A shared random stream or stateful conversation can violate this assumption. Matching the number of questions alone cannot establish equivalence.

Use a full run if the caller needs every failure, outputs for another system or a score averaged across tasks. The rule here also assumes binary accuracy. It does not implement weighted examples, F1, continuous rewards or significance tests.

## Score files

Write one complete JSON object per line in chronological order. An ID is a unique nonempty string. Each task maps to two integers, `[correct, total]`. Every report in a file must use the same tasks and denominators.

```jsonl
{"id":"baseline","tasks":{"routing":[9,10],"extraction":[90,100]}}
{"id":"candidate","tasks":{"routing":[9,10],"extraction":[88,100]}}
```

This [example](../examples/passing.jsonl) passes at the two-point boundary. A one-question loss on routing would cost ten points. The [rejection example](../examples/change.jsonl) illustrates that case.

### Check one pair

```sh
python3 -m kernellab_eval check examples/passing.jsonl --json
python3 -m kernellab_eval check examples/change.jsonl --json
```

The second command intentionally exits with code `1`. For `check`, approval is `0`, rejection is `1` and invalid input is `2`. The report describes what would have been requested if the candidate had been scored on demand.

### Compare orders over time

```sh
python3 -m kernellab_eval replay examples/reports.jsonl \
  --profile examples/profile.jsonl --first boolq --drop 2 --detail --json
```

The first complete report is counted in full. After each approval, that candidate becomes the next baseline. A rejection leaves the last approved model in place. A sequence of small approved declines can accumulate relative to the original model. For a fixed reference, run `check` separately for each pair.

| Output key | Ordering rule |
|---|---|
| `alphabetical` | Sort by task name. |
| `smallest` | Sort by question count. |
| `first` | Try the task named by `--first`, then the remaining tasks by size. |
| `adaptive` | Start with the smallest task. Count only the first failure each time and rank by `(observed failures + 1) / total`, highest first. |
| `history` | For each task, count declines beyond the threshold between adjacent complete reports in `--profile`. Rank by `(declines + 1) / total`, highest first. Freeze the result. |

The profile must be separate from the evaluated reports. The loader checks for overlapping IDs and changes in task sizes. You must ensure the underlying questions match and that the profile was available before the evaluation. The CLI reports profile work separately. Add that work to the history order if you need to collect new scores.

`--detail --json` includes the first failure on each route and the failures in the full report. The full scan is used for verification only. `replay`, `demo` and `benchmark` exit successfully if the simulation completes and its checks pass, even when a candidate fails.

### Built-in data

```sh
python3 -m kernellab_eval benchmark
python3 -m kernellab_eval benchmark --window late
python3 -m kernellab_eval benchmark --window pair
python3 -m kernellab_eval benchmark --batches --json
```

The first three commands have complete task totals only. The batch example uses two other training runs and checks after every 16 questions where possible. See [the study design](experiments.md) for the specific comparisons.
