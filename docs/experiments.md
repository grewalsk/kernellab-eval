[KernelLab Eval](evaluation.md) / Experiments

# What changes when a test can stop early?

The release policy requires every task to stay within two percentage points of its previous accuracy. A single failure determines rejection. This page separates replays of recorded scores from a timed run that actually called a model.

## Training checkpoints

The [DataDecide task study](../studies/checkpoints/scale/protocol.md) uses 24 training mixes, 14 model sizes from 4M to 1B parameters and three seeds. Each of the 1,008 runs starts with its first complete, positive checkpoint. Later candidates are compared with the last approval in the same run. This simulates a release policy on checkpoints collected during training.

We use the published `acc_per_char` score on ARC Challenge, ARC Easy, BoolQ, HellaSwag and WinoGrande. Their test sets contain 1,172, 2,376, 3,270, 10,042 and 1,267 questions respectively. A full evaluation takes 18,127 questions. Only whole-task results are available for this comparison.

A separate DCLM-Baseline 150M run, seed 14, sets the history order. We excluded the entire DCLM-Baseline mix from the replay. Other mixes can share underlying data sources. All orders reproduced the same 8,075 approvals and 10,501 rejections. Work includes each starting baseline in full.

| Order | Questions scored | Questions skipped | Share skipped |
|---|---:|---:|---:|
| Full suite | 354,999,168 | 0 | 0.00% |
| Alphabetical | 238,895,123 | 116,104,045 | 32.71% |
| Smallest task first | 241,116,234 | 113,882,934 | 32.08% |
| Adapt to earlier first failures | 206,304,308 | 148,694,860 | 41.89% |
| BoolQ first, then by size | 200,800,594 | 154,198,574 | 43.44% |
| Order by prior scores | 200,460,678 | 154,538,490 | 43.53% |

**Most of the difference comes from testing BoolQ early.** In the history order it was the first failure in 9,780 of 10,501 rejections. The prior scores reduced work by 339,916 questions relative to starting with BoolQ by hand. Collecting that profile from scratch would cost 561,937 questions. On this panel the simpler order costs less if the profile has to be collected.

Removing BoolQ changes the release rule. In that four-task experiment 1,770 candidates failed and the history order skipped 7.82% of questions. The [full results](../results/checkpoints.json) include zero- and one-point tolerances, model-size breakdowns and a retrospective search over static orders. The [run records](../results/trajectories.json) preserve the reference decisions as per-run digests.

## Checkpoint selection

Late checkpoints often pass, which leaves fewer opportunities to stop. Each window below starts over with a fresh full baseline. The last quarter rounds the checkpoint count up and includes at least two checkpoints.

| Window | Decisions | Rejections | Skipped with prior scores | Skipped on 1B runs only |
|---|---:|---:|---:|---:|
| All positive checkpoints | 18,576 | 10,501 | 43.53% | 23.83% |
| Last quarter | 4,392 | 1,445 | 21.73% | 9.46% |
| Final two checkpoints | 1,008 | 123 | 4.92% | 1.14% |

Shares divide total skipped questions by total full evaluation questions over the selected runs. The [window analysis](../results/windows.json) also repeats the calculation for the publisher's primary metric on each task. Changing the metric changes the decisions.

## Stopping inside a task

A separate [item-level study](../studies/checkpoints/replication/protocol.md) uses DCLM-Baseline 150M seeds 15 and 2. Seed 14 supplies the same test order. The 60 decisions include 25 approvals. Each batch contains up to 16 fixed examples. Use the [offline explorer](usage.md#checkpoint-explorer) to inspect these decisions by batch.

| Stopping condition | Questions scored | Share skipped |
|---|---:|---:|
| Run every task | 1,123,874 | 0.00% |
| Wait for a completed task to fail, history order | 605,146 | 46.16% |
| Check after every batch, BoolQ first then by size | 594,751 | 47.08% |
| Check after every batch, history order | 593,579 | 47.18% |

Within-task stopping avoided another 11,567 questions with the order held fixed. [Per-seed totals](../results/batches.json) and [individual decisions](../results/batch-decisions.json) include all three thresholds. In both checkpoint studies questions are a unit of work. Their runtime varies with the inputs, model and hardware.

## Prompt edits

The [prompt experiment](../studies/prompts/prompt_ci/protocol.md) ran Qwen2.5-0.5B-Instruct through `lm-eval` 0.4.13 on an Apple M1 Pro CPU, with two threads, greedy decoding and FP32 weights. It evaluated six English MMLU-Redux subjects with 16 questions each. Each proposal was compared to the same original prompt. The [exact prompt changes](../studies/prompts/prompt_ci/design.py) asked for a letter alone or a letter followed by a brief explanation.

Both edits scored 7/16 on high school geography, down from 8/16. One extra error here is 6.25 percentage points. Geography was first alphabetically, so this order happened to catch both failures immediately. Each edit scored 50/96 overall against 51/96 for the baseline. Both would pass a two-point rule on aggregate accuracy. The per-subject rule matters.

<picture>
  <source media="(max-width: 640px)" srcset="../figures/prompt-timing-mobile.png"/>
  <img src="../figures/prompt-timing.png" alt="Mean CPU time to a decision for the two rejected edits and an unchanged prompt. Points show the three runs." width="100%"/>
</picture>

Bars and labels show means in seconds. Circles show the three original processes and diamonds show three new processes run after packaging. The left panel sums the two edited prompts. The right panel shows the unchanged prompt evaluated once per process.

| Evaluation order | Questions for both edits | Original mean | Repeat mean |
|---|---:|---:|---:|
| Full suite | 192 | 75.17 s | 43.97 s |
| Stop on first alphabetical failure | 32 | 10.56 s | 5.91 s |
| Start with the cheapest prior task | 64 | 16.69 s | 10.25 s |

In each run three fresh processes rotated candidate and order. The timer includes planning, native stop setup, task construction, generation, scoring and in-memory checks. It excludes shared model and dataset loading, the earlier baseline, warm-up, logging and independent verification. The unchanged prompt passed all six tasks every time. Its timing spread illustrates how much wall time can vary for equal work.

The [original run](../studies/prompts/prompt_ci/numbers.json) and the [repeat](../studies/prompts/replication/numbers.json) each contain 27 decisions across three prompts, three orders and three processes. The [scorer replay](../studies/prompts/prompt_ci/verify.py) checked 1,728 item evaluations per run, including repeated questions. Generated tokens, scored items and decisions agreed. Both sets of logs are retained because absolute timing varied considerably on this machine.

This small panel does not estimate how often a new prompt fails. No results here establish a change in online generation speed, production latency or dollars per request.

[Run the checks](reproduction.md) · [Use your scores](usage.md#score-files) · [Back to evaluation](evaluation.md)
