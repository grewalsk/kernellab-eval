# Labeled review workload

Run the M1 Pro implementation on a separate local release. Use Qwen2.5-0.5B-Instruct with four-bit weights. Each request group contains four reviews. The text comes from the Yelp portion of [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604) by D. Kotzias (2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See Kotzias, Denil, de Freitas and Smyth, [From Group to Individual Labels Using Deep Features](https://doi.org/10.1145/2783258.2783380).

This is an exploratory task chosen after observing the support routing and extraction failures. It tests the full optimizer on an application with an objective label on every request. The small model is frozen. The examples and replay may overlap its pretraining data.

## Observed results

The [test design](https://github.com/grewalsk/kernellab-eval/blob/f1bf0a10335fcb9c4a52611c788a2779dfd967d2/docs/inference/reviews.md) was committed before this measurement. One [search](../../results/inference/metal-reviews/selection.json) tested 16 plans, verified 11 and chose aligned prompt processing, indexed cache writes and [five generated projection kernels](../../results/inference/metal-reviews/kernels/). The reference and selected model each passed 27/32 tuning labels, 27/32 verification labels and 25/32 audit labels.

Both systems classified **103 of 128** held-out reviews correctly (80.5%). All [256 generated IDs and reply fields](../../results/inference/metal-reviews/independent.json) matched a separate MLX-LM load. The score checks matched all **38,895,616** vocabulary values across the distinct inputs.

| Expected label | Reference | Selected | Accuracy |
|---|---:|---:|---:|
| Negative | 63 / 64 | 63 / 64 | 98.4% |
| Positive | 40 / 64 | 40 / 64 | 62.5% |

Positive reviews account for 24 of the 25 misses. The experiment used the overall 75% requirement on each split. A separate, retrospective 75% requirement **per label** fails. The [class file](../../results/inference/metal-reviews/labels/yelp.json) stores the source labels in replay order as 0 for negative and 1 for positive, without review text.

| Control | Mean per call | p95 per call | Time per correct label | Time saved | 95% interval | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| Serial MLX-LM | 252.1 → 196.3 ms | 275.4 → 212.3 ms | 78.3 → 61.0 ms | 22.1% | 21.2–23.0% | 191 / 192 |
| Generated kernels disabled | 206.6 → 199.7 ms | 229.8 → 221.8 ms | 64.2 → 62.0 ms | 3.3% | 0.9–5.3% | 175 / 192 |

The [paired runs](../../results/inference/metal-reviews/) timed complete groups of four, including wrong answers. Each row compares its own control with the same saved plan. The interval resamples 32 distinct groups with all six repetitions together. The serial comparison met the timing criteria. First-ID p95 per call rose from 60.7 to 187.4 ms. Processing short labels leaves little time for decoding after the first ID.

Native batch generation · The control changed an answer on line 1. Its timing is excluded from the table.

Tuning and loading took 194.3 seconds. At the measured mean savings it would take about 3,481 four-review calls to recover that time against an already warm serial model, excluding HTTP, server startup, validation replays and retuning. The [client experiment](clients.md) measures separate single-request HTTP clients on this same model.

## Inputs

The [builder](../../examples/inference/reviews.py) fixes the text and two original demonstrations. It deduplicates reviews by case and whitespace, selects equal numbers of positive and negative labels in hash order and independently shuffles each split using a second hash. Compare lower-case `positive` and `negative` after stripping outer whitespace. Reject explanations, additional punctuation or different capitalization. Stop at the end-of-sequence ID or six generated IDs.

| Data | Rows | SHA-256 |
|---|---:|---|
| [Source ZIP](https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip) | 1,000 Yelp | `afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343` |
| Selection | 32 tune, 32 verify, 32 audit | `0c25ca1b7432e16d548cf8b302e15e1db4a57e745a01443c78324fd02715d836` |
| Independent replay | 128 | `14664936574dc01ee4d9f1a8e4b76f27fa37dea4aef7deeda1465a753ef5d54d` |

## Acceptance

- Require at least 75% correct separately on every selection split. Require exact generation and score checks. Set a 1,024 MiB active allocation limit. For verification and final audit require at least 3% less time than serial and no increase in p95 completion time. Verify every screening survivor. Use the default search seed, two passes and no compiler control.
- Allow a single search. Keep any failure, including returning the reference. Do not revise prompt wording, inputs, caps or thresholds in response to results.
- If a release activates, use a separate MLX-LM load on the independent replay. Require the same 75% quality threshold and exact outputs there. Count all wrong answers. Exclude any comparison with a mismatched answer or score.
- If an optimized plan activates, compare to serial stock and, when applicable, to the same plan with its generated kernels disabled. Use two counterbalanced passes per process and seeds 73, 110 and 147, reversing the order of the controls on seed 110. Check native MLX-LM batch generation separately with seed 73. A control identical to the winner needs no replay.
- The primary measurement is warm wall time over complete calls against serial. Report its paired interval, mean and p95, plus time per correct label including time spent on wrong answers. Use the [standard resampling method](benchmarks.md#after-activation). Only describe a successful reduction if the interval for time saved is above zero and the optimized p95 is no higher. Report regressions as well. A single batch ends when all four results are available.
- Use a separate process monitor during this local experiment. Stop a run if the measured process footprint exceeds 2,400 MiB. Do not combine partial measurements.

## Reproduction

Use the [Apple installation](guide.md#installation) with the pinned model. Choose a new state directory.

```sh
python examples/inference/fetch.py qwen
python examples/inference/reviews.py --out local/reviews
state=local/reviews/state
trace=local/reviews/replay.jsonl
kernellab optimize --model assets/Qwen2.5-0.5B-Instruct --gpu metal \
  --precision q4 --workload local/reviews/selection.jsonl --state "$state" \
  --min-quality 0.75 --max-p95-ratio 1 --max-peak-mib 1024 --rounds 2 --verify-all
python -m scripts.verify_generation --state "$state" --workload "$trace" \
  --output local/reviews/independent.json
```

If the selected configuration includes generated kernels, run both controls. Omit `no-kernels` otherwise. If the reference was retained, use `kernellab report --state "$state" --output local/reviews/report.html` to inspect the outcome.

```sh
for seed in 73 110 147; do
  controls="serial no-kernels"
  if [ "$seed" = 110 ]; then controls="no-kernels serial"; fi
  for control in $controls; do
    kernellab check --state "$state" --workload "$trace" --min-quality 0.75 \
      --against "$control" --rounds 2 --seed "$seed" \
      --output "local/reviews/$control-$seed.json"
  done
done
python -m scripts.summarize_inference local/reviews/serial-*.json
kernellab check --state "$state" --workload "$trace" --min-quality 0.75 \
  --against batch --rounds 2 --seed 73 --output local/reviews/batch.json
```

The last command may exit with status 2 if native batching changes an output. Its JSON contains the decision.

### Inspect individual classes

Use the serial JSON files from the three processes above. The first command is expected to exit with status 2 for the saved predictions. It prints the per-class result before exiting. The second command produces an offline interactive report for the original overall comparison.

```sh
python -m scripts.deadline --workload "$trace" --independent local/reviews/independent.json \
  --deadline-ms 500 --by-label --min-per-label 0.75 local/reviews/serial-*.json
python -m scripts.replay_report --state "$state" --workload "$trace" --by-label \
  --output local/reviews/answers.html local/reviews/serial-*.json local/reviews/independent.json
```

Unlike the [default private report](guide.md#check-accuracy-by-label), this export includes the expected class names.
