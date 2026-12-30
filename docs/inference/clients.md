[KernelLab](../../README.md) / Inference / Client load

# Individual clients on a shared server

This is an exploratory follow-up to the [review experiment](reviews.md). The independently loaded reference and selected model have already matched all 128 answers, with **103 correct labels**. Keep the same checkpoint, prompts, labels, release and output limits. This test does not contribute any new independent labels or affect plan selection.

## Test design

- Use the Apple M1 Pro with Qwen2.5-0.5B-Instruct Q4 and the review plan that passed the selection audit. Every client sends one review at a time to `POST /generate` on loopback. Each client waits for its entire answer before sending the next review. Use eight clients as the main case. Run one client separately to measure the cost at low concurrency.
- Compare the active release with stock serial MLX-LM. Also test the same plan with its generated kernels disabled. Run the same HTTP queue for all three, with a five millisecond window. Stock has batch size one and never waits for additional requests. Only the server may form batches. Reuse the weights and runners in one process. Exclude loading, client setup, warming, shutdown and offline checks from the timers.
- Use seed 443. Give each client a fixed slice of the shuffled reviews for each pass. Use equal slices and the same per-client order across controls in one pass. Let the real arrival order vary. Rotate the order of the three configurations across three passes so each runs first, second and third once. Use a warmup of one request per client and configuration before timing. Do not discard slow requests.
- Count every HTTP request from connection through JSON decoding. Measure each run from first send to last response. The **primary metric** is correct responses within **500 ms** per wall second, including time spent on incorrect and late replies. This deadline is illustrative. Compare p95 response time, total throughput, correct replies, late replies and observed batch sizes as well. Use nearest-rank p95 over all requests at each setting. Show the individual passes. A higher rate with worse p95 is a tradeoff.
- Require the timed token IDs, text, prompt lengths and stop reasons to match serial generation. After timing, rerun every distinct ordered group actually formed by each compiled plan, including partial batches, against reference vocabulary scores. Require exact matches. Enforce the saved 1,024 MiB allocation limit during inference and monitor the process with a 2,400 MiB stop threshold. Preserve failures. Do not report passing performance from a control with any incomplete or invalid schedule.
- These are short, closed-loop runs. They measure how fast a fixed set of clients can complete jobs. They do not model an independent arrival process, external transport, continuous production load, billing or an optimized third-party serving framework.

## What the server will group

The first launch stopped during preflight, before any client sent a prompt. The benchmark expected a fresh cache. The saved review plan instead uses **aligned prefix reuse** inside one request. The [scheduler](../../kernellab/dispatch.py) uses that plan for a caller-supplied array but never shares the prefix cache across separate requests. The revised measurement tool accepts this deployment and verifies that no cross-request grouping takes place. No server or model code changed.

The primary replay still uses the review plan and the same settings. A separate follow-up applies the same protocol and quality floor to the [existing four-way plan](../../results/inference/metal-cache/), which uses fresh caches. This deployment was already selected on longer questions. It may combine requests. The two plans also differ in their generated kernels. Each experiment compares a deployment with its own controls. They are recorded in different processes and do not isolate the effect of changing the cache policy.

Both experiments use the same reviews with no additional search or changes to label rules. The extra deployment must first reproduce the 128 answers using its own independent framework check. The [original protocol](https://github.com/grewalsk/kernellab-eval/blob/9e825a5/docs/inference/clients.md) predates this preflight finding.

## Reproduction

Use the [review selection and independent check](reviews.md#reproduction) first. The replay requires a Metal plan with batch capacity above one, generated kernels and full score checks. Every prompt in the replay must be distinct, held out and labeled. The number of prompts must be divisible by the number of clients.

```sh
d=local/reviews
python -m scripts.sample_footprint --state "$d/state" \
  --workload "$d/replay.jsonl" --client-check "$d/independent.json" \
  --limit-mib 2400 --output "$d/clients.json" --samples "$d/process.json"
python -m scripts.client_results "$d/clients.json" \
  --independent "$d/independent.json" --deadline-ms 500
```

The [monitor](../../scripts/sample_footprint.py) launches [the replay](../../scripts/client_replay.py) with the settings above. A failed replay exits without publishing a complete timing file. Its process log records the exit code. To change the window, client counts or schedule, run the replay directly. Use fresh output paths. The following command uses no external process monitor.

```sh
python -m scripts.client_replay --state "$d/state" --workload "$d/replay.jsonl" \
  --independent "$d/independent.json" --clients 1 8 --seed 443 \
  --window-ms 5 --deadline-ms 500 --output "$d/other-run.json"
```

The [CPU verifier](../../scripts/client_results.py) checks the schedule, client timing intervals, dispatch groups, independent label totals, memory readings and score coverage. Its optional `--deadline-ms` recomputes counts without another model call. The replay records request ordinals, correctness flags, token counts, timing and group order. It omits prompts and generated text. Treat the raw records as private when the order or outcomes are sensitive.

For the second experiment, use the existing general batch deployment in `.kernellab` from the [Apple search](benchmarks.md#reproduce) and the same review file. Set the quality rule on the replay explicitly because the general workload had no labels. This does not change the saved policy.

```sh
d=local/reviews
python -m scripts.verify_generation --state .kernellab --workload "$d/replay.jsonl" \
  --output "$d/other-independent.json"
python -m scripts.sample_footprint --state .kernellab --workload "$d/replay.jsonl" \
  --client-check "$d/other-independent.json" --min-quality 0.75 --limit-mib 2400 \
  --output "$d/other-clients.json" --samples "$d/other-process.json"
```
