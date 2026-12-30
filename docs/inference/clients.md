[KernelLab](../../README.md) / Inference / Client load

# Individual clients on a shared server

This is an exploratory follow-up to the [review experiment](reviews.md). The independently loaded reference and selected model have already matched all 128 answers, with **103 correct labels**. Each comparison holds the checkpoint, prompts, labels, release and output limits fixed. This test does not contribute any new independent labels or affect plan selection.

With eight clients, the plan selected on four-review arrays delivered **0.63 correct replies per second within 500 ms**, down from 2.66 for serial inference. The queue kept all the requests separate. Total wall time rose 8.7% and p95 rose 32.3 ms. The kernel-free control finished more correct replies in time than the selected plan, but its p95 was worse.

A second deployment could combine independent requests. It served 96 full groups of four. Against its own serial control, **14.55 correct replies per second** met the deadline, up from 1.63. Wall time fell 16.3% and p95 fell 92.3 ms. Most of the improvement was already present with generated kernels disabled. Enabling them reduced wall time a further 4.3% and p95 by 18.9 ms.

**One client favored serial execution in both tests.** The selected plans finished 8.0% and 14.8% fewer correct replies per second, respectively. All correct replies reached the single client within 500 ms.

Deadline counts change sharply near the center of the response time distribution. Use the Client load panel in the [offline explorer](explorer.html) to recompute results for a different deadline. Each deployment ran in one process. The three passes reuse the same reviews. Compare each plan against its own controls, and avoid attributing the difference between the experiments to a single setting.

A [follow-up with automated client selection](queued.md) used **256 additional reviews**. The `--clients 8` search tried each eligible batch width in the request queue before choosing a configuration. Compared with serial MLX-LM, it used 18.6% less wall time and request p95 went from 612.5 to 448.4 ms. Versus the original array plan, it used 24.9% less wall time. All three configurations passed 201 labels. At one client the plan used 19.3% more time than serial.

## Measurements

Each row covers **384 requests** from the same 128 reviews, repeated three times. Every configuration returned the same answers. Of the 384 replies per row, 309 passed the label check and 75 were wrong. The number of passing answers delivered in time can be lower. Wall time includes late and incorrect requests. A client deadline applies to that individual HTTP response, even if the server combined its work with other requests.

The [protocol update](https://github.com/grewalsk/kernellab-eval/blob/ec931a9f6b40421bfcd44726cc7b12a7f85fa139/docs/inference/clients.md) was recorded after preflight and before either measured run. The [review results](reviews.md#observed-results) show the accuracy by label. The 75% overall floor was met. Positive labels alone reached 62.5%.

### Review plan

One request at a time · [Raw HTTP requests and process samples](../../results/inference/metal-reviews/clients/) · [Selected plan](../../results/inference/metal-reviews/selection.json)

| Clients | Configuration | Replies/s | p95 | Correct within 500 ms | Correct in time/s | Wall ms per correct reply in time |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Serial MLX-LM | 15.48 | 564.3 ms | 66 / 384 | 2.66 | 375.9 |
| 8 | Generated kernels disabled | 14.62 | 763.8 ms | 22 / 384 | 0.84 | 1,194.2 |
| 8 | Selected | 14.23 | 596.5 ms | 17 / 384 | 0.63 | 1,586.8 |
| 1 | Serial MLX-LM | 15.45 | 68.1 ms | 309 / 384 | 12.43 | 80.4 |
| 1 | Generated kernels disabled | 15.24 | 70.0 ms | 309 / 384 | 12.26 | 81.6 |
| 1 | Selected | 14.22 | 73.6 ms | 309 / 384 | 11.44 | 87.4 |

Correct replies in time per second on each eight-client pass

| Configuration | First | Second | Third |
|---|---:|---:|---:|
| Serial MLX-LM | 3.14 | 1.79 | 3.07 |
| Generated kernels disabled | 0.52 | 0.96 | 1.08 |
| Selected | 0.67 | 0.44 | 0.79 |

The selected plan kept all eight clients’ requests separate. The two compiled configurations passed score checks on all 256 combinations of plan and ordered group across the one- and eight-client tests, including warmups. The sampled process peak was 1,187.9 MiB.

### General batch plan

Independent batching allowed · [Raw HTTP requests and process samples](../../results/inference/metal-cache/clients/) · [Selected plan](../../results/inference/metal-cache/selection.json)

| Clients | Configuration | Replies/s | p95 | Correct within 500 ms | Correct in time/s | Wall ms per correct reply in time |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Serial MLX-LM | 15.28 | 554.4 ms | 41 / 384 | 1.63 | 613.0 |
| 8 | Generated kernels disabled | 17.48 | 481.0 ms | 304 / 384 | 13.84 | 72.3 |
| 8 | Selected | 18.26 | 462.1 ms | 306 / 384 | 14.55 | 68.7 |
| 1 | Serial MLX-LM | 14.97 | 83.8 ms | 309 / 384 | 12.05 | 83.0 |
| 1 | Generated kernels disabled | 13.76 | 81.8 ms | 309 / 384 | 11.07 | 90.3 |
| 1 | Selected | 12.75 | 84.6 ms | 309 / 384 | 10.26 | 97.5 |

Correct replies in time per second on each eight-client pass

| Configuration | First | Second | Third |
|---|---:|---:|---:|
| Serial MLX-LM | 2.30 | 1.77 | 0.84 |
| Generated kernels disabled | 14.23 | 14.18 | 13.13 |
| Selected | 14.67 | 14.87 | 14.13 |

The selected plan grouped 384 of 384 timed requests from eight clients. The two compiled configurations passed score checks on all 452 combinations of plan and ordered group across the one- and eight-client tests, including warmups. The sampled process peak was 1,184.6 MiB.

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

Both experiments use the same reviews with no additional search or changes to label rules. The extra deployment must first reproduce the 128 answers using its own independent framework check. The [original protocol](https://github.com/grewalsk/kernellab-eval/blob/9e825a5a758a0002a605d7df20c6cb6be3acdef5/docs/inference/clients.md) predates this preflight finding.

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
