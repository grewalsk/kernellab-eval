[KernelLab](../../README.md) / Inference / Measurements

# Generation on two GPUs

Both runs use [Qwen2.5-0.5B-Instruct](../../examples/inference/qwen.json), greedy decoding and the same checkpoint and precision on both sides of a comparison. The two devices have **different workloads and precision**. Compare within a row.

[Raw records](../../results/inference/) · [Local explorer](explorer.html) · [Reproduce](#reproduce) · [Failures](#failed-comparisons) · [Earlier runs](#earlier-runs)

## After activation

KernelLab replayed 12 distinct held-out calls per device from [Databricks Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k). Each call held four simultaneous questions on Metal or one question on CUDA. All questions had a 48-token limit. No replay question appeared in the corresponding search, verification or final audit split.

<!-- times:start -->

| Device | Control | Mean, control → plan | p95, control → plan | Time saved | 95% interval | Faster pairs |
|---|---|---:|---:|---:|---:|---:|
| M1 Pro | Serial | 939.0 → 541.4 ms | 1,056.1 → 554.5 ms | 42.3% | 41.8–42.9% | 72 / 72 |
| M1 Pro | Without generated kernels | 669.9 → 541.6 ms | 689.2 → 560.0 ms | 19.2% | 18.7–19.6% | 72 / 72 |
| T4 | Serial | 1,214.1 → 341.5 ms | 1,551.3 → 378.3 ms | 71.9% | 71.3–72.4% | 72 / 72 |
| T4 | Without generated kernels | 391.1 → 340.1 ms | 423.1 → 365.3 ms | 13.0% | 12.7–13.3% | 72 / 72 |
| T4 | Without packing | 354.1 → 338.8 ms | 381.3 → 364.3 ms | 4.3% | 4.0–4.7% | 72 / 72 |
| T4 | `torch.compile` (CUDA Graphs) | 928.5 → 339.3 ms | 1,009.6 → 367.5 ms | 63.5% | 63.3–63.6% | 72 / 72 |

<!-- times:end -->

A call starts before chat formatting and tokenization. The clock stops after generation, text assembly and device synchronization. The table excludes startup, tuning, the separate correctness replay, queuing and network travel. Warmup uses the same input for both runners. A shape encountered later can still incur one-time work.

The serial control uses stock MLX-LM or Hugging Face Transformers with PyTorch SDPA. For a burst, stock runs each prompt in order. Disabling generated kernels keeps the selected engine, precision, batch size, attention and cache layout, with the same weight packing on CUDA. Disabling packing keeps the generated CUDA kernels. Each row is separately paired. Ratios from different rows cannot be added together.

The [second compiler control](../../scripts/compile_control.py) uses the same Transformers static cache with PyTorch’s nondefault `backend="cudagraphs"`. It checks that compilation ran, graph roots exist, no skips were reported and all scores match. After the timed trials, the two later runs also count actual calls to `CUDAGraph.replay` on an additional generation. The first run recorded graph roots and counters only. These measurements apply to this specific backend. The Inductor comparison is recorded separately below.

Each process loads the same locked release and runs two passes. The first runner for a given input flips on the second pass. The per-process seeds are 73, 110 and 147. The [summarizer](../../scripts/summarize_inference.py) computes time saved as `1 − sum(plan time) / sum(control time)`. A paired percentile bootstrap resamples the 12 whole calls 10,000 times with seed 20261230, keeping all repetitions of a call together. The intervals describe these particular calls conditional on the selected release. They exclude model and hardware variation, temporal autocorrelation and uncertainty in plan selection. The current Mac results use freshly selected releases after a change to the allocation policy. The Apple traces are disjoint from model selection, but were also used for the [previous version](#earlier-runs). A separate process sampled memory. The T4 results use the [measured runtime source](https://github.com/grewalsk/kernellab-eval/tree/3ca590b3726eeeeedc8aad25e69fb3d82853baf2). The update changed only the Metal engine and reporting in the runtime package. CUDA was not rerun for that update.

### First token and session length

<!-- latency:start -->

On the M1 Pro, p95 time to the first generated ID rose from **42.7 ms to 128.9 ms** even as the complete burst got faster. A latency-sensitive application should set an explicit limit.

- **M1 Pro** · 204.5 → 354.6 generated tokens/s. About **623 calls** would cover 247.4 s of tuning at the observed rate.
- **T4** · 37.8 → 134.4 generated tokens/s. About **294 calls** would cover 256.4 s of tuning at the observed rate.

<!-- latency:end -->

First token means the first ID available to the host for the **whole call**. It does not measure when each HTTP client sees text. The CUDA reference had no first-token callback in these comparisons. Supply `--max-first-token-ms` during optimization for a workload with a first-token deadline. That enables an instrumented Transformers reference and can change timings.

The offline explorer lets you vary the number of calls. Its estimate charges one complete tuning run, including loading and validation, against an already warm stock model. It assumes repeated calls at the measured mean, with no additional idle time, service startup, queueing or retuning. This estimates device time. A bill also depends on utilization, pricing and what else can run on the device.

Warm averages can hide first-use costs. A single [shadow request on the T4](../../results/inference/cuda/runtime/shadow.json) took **300.2 ms on the candidate and 280.1 ms on the reference** after the startup check. It was a functional check on one prompt with a 24-token limit. Both runs were required in shadow mode. The same file contains a separate smoke test of first-token instrumentation on a different prompt.

### Single requests on the M1 Pro

A second search used the same Q4 model with a [single-prompt workload](../../examples/inference/checked.jsonl). This run required first-token p95 at or below 150 ms, no increase in p95 completion time during selection, at most 1,024 MiB measured peak and 75% of the keyword checks in each split. The plan passed 8/8, 8/8 and 7/8 checks. It uses [six Metal specializations](../../results/inference/metal-cache-single/kernels/), batch one and masked attention.

<!-- single:start -->

On [12 held-out questions](../../results/inference/metal-cache-single/) with a 48-token limit, mean generation time fell from **232.1 to 213.8 ms**. This saved 7.8% of the serial time, with a 95% paired interval of 6.2–9.4%. The selected plan was faster in 68 of 72 pairs. Completion p95 fell from 271.6 to 230.3 ms and first-token p95 fell from **42.7 to 37.8 ms**. Against the same engine with generated kernels disabled, the plan used 6.4% less time (64 of 72 pairs faster).

All 576 token IDs and 87,515,136 vocabulary values matched. A separate MLX-LM load verified the replies. At the observed rate it would take about 2,363 calls to recover 43.0 seconds of tuning.

<!-- single:end -->

The prompts, tuning data and machine load differed from the burst test. The comparison here uses a separate paired stock measurement. The 150 ms limit applies to the measured p95 at selection time. Future calls may exceed it. Token timing measures internal generation. The API returns the complete answer.

### Mixed HTTP requests on the M1 Pro

A [loopback server](../../kernellab_profiles.py) ran a mixed workload of 96 Dolly questions held out from both searches. One client sent 48 individual calls and 12 arrays of four, with a 48-token limit. Automatic routing sent single calls to the batch-one plan and arrays to the batch-four plan. Both fixed controls used the same server and weights. Both layouts stayed loaded throughout.

| Policy | Mean HTTP time | HTTP p95 | First ID p95 | Peak allocated |
|---|---:|---:|---:|---:|
| Always single | 347.4 ms | 848.8 ms | 35.8 ms | 914.8 MiB |
| Always batch-four | 361.0 ms | 543.1 ms | 122.8 ms | 912.8 MiB |
| Automatic | 286.5 ms | 545.6 ms | 121.9 ms | 916.2 MiB |

Automatic routing used 17.5% less time (95% interval for time saved, 16.1% to 18.6%) than always selecting the single-request plan. Against the fixed batch-four plan it used 20.6% less time (95% interval for time saved, 19.9% to 21.5%).

Each call visited every policy in each timing position once. The [raw data](../../results/inference/metal-cache-mixed/) cover 180 timed calls per policy, plus six warmups excluded from the totals. The timer runs from connecting on loopback to decoding the complete JSON response. It includes the queue with a 5 ms window. First ID is an internal generation measurement. The API returns complete replies.

Every HTTP answer matched the serial reference. After timing, both plans reproduced 4,569 token IDs and 694,195,584 vocabulary scores each. Independent MLX-LM loads confirmed all reply fields. A [separate live check](../../results/inference/metal-cache-mixed/profiles-live.json) verified requests with one through five prompts, four concurrent clients, shadow generation and the chat endpoint. That launch took 17.1 s to answer its first health check.

This exploratory test uses one warm process, with order randomized by seed 731 and three rotations. Intervals resample 48 single and 12 grouped calls separately, retaining all three repetitions of a sampled call. There were 10,000 draws with seed 20261230. Results depend on this mix. They exclude startup, tuning and checks. Keeping two packed layouts costs memory. The fixed controls also retained both. The replay measures one outstanding HTTP call at a time. It gives no estimate of performance under sustained load.

[Reproduce this experiment](#replay-a-mix-of-requests-over-http) or [serve both plans](guide.md#automatic-routing-on-apple-silicon).

### Four HTTP clients on the Mac

The [HTTP replay](../../scripts/http_replay.py) used the same warm, selected plan on both routes and started four independent clients together. The timer includes connecting over loopback, queueing, generation, reading all replies and decoding JSON. One route processed requests one by one. The other waited up to 5 ms to combine compatible calls. There were 24 paired bursts and 96 requests on **each** route. All answers were checked against serial stock.

| API setting | Mean time until all four finished | p95 per request | Requests/s |
|---|---:|---:|---:|
| Separate | 1,216.1 ms | 1,219.9 ms | 3.29 |
| Group arrivals for up to 5 ms | 543.5 ms | 554.3 ms | 7.36 |

[Recorded requests](../../results/inference/metal-cache/http.json) include timings and batch sizes. These short synchronized bursts do not model continuous production traffic. At low traffic a waiting window can add latency.

### Eight review clients on the Mac

The [closed-loop review experiment](clients.md) compared two saved deployments with their own serial controls. Each client sent a new request after receiving its last reply. The primary measure counts correct labels returned within 500 ms per second of wall time. Each row represents three passes through 128 reviews. The model answered the same 103 correctly on every pass.

| Deployment | Correct in time per second, serial → selected | HTTP p95, serial → selected |
|---|---:|---:|
| Review plan with prefix reuse | 2.66 → 0.63 | 564.3 → 596.5 ms |
| General plan with fresh caches | 1.63 → 14.55 | 554.4 → 462.1 ms |

Only the second deployment could group independent arrivals. Total wall time rose 8.7% for the first plan and fell 16.3% for the second. With **one client**, both were slower than their own serial controls. The plans differ in their generated kernels and cache handling. Their measurements came from separate processes.

A [follow-up with automated client selection](queued.md) used **256 additional reviews**. The `--clients 8` search tried each eligible batch width in the request queue before choosing a configuration. Compared with serial MLX-LM, it used 18.6% less wall time and request p95 went from 612.5 to 448.4 ms. Versus the original array plan, it used 24.9% less wall time. All three configurations passed 201 labels. At one client the plan used 19.3% more time than serial.

On [256 more reviews with alternating traffic](varying.md), automatic switching took 10.3% less time than fixed single-request serving and 0.4% less than the fixed batch plan. It missed the preset 3% threshold against the fixed batch plan. Other GPU work shared the Mac during this comparison.

## What the search selected

| | Apple M1 Pro | NVIDIA Tesla T4 |
|---|---|---|
| Input representation | MLX Q4, groups of 64 | PyTorch FP16 |
| Search / verify / final audit | 8 / 8 / 48 prompts | 8 / 8 / 8 prompts |
| Decode share in diagnostic profile | 90% | 88% |
| Operator checks passed | 54 of 54 | 16 of 16 |
| Plans screened / verified | 12 / 9 | 16 / 12 |
| Selected engine | MLX compiled decode, batch 4 | CUDA Graphs, batch 1 |
| Attention and cache | Indexed writes, 128-token allocation units | Grouped attention, 64-token allocation units |
| Specializations | [Five tiled Q4 projections](../../results/inference/metal-cache/kernels/) | [Rotary embedding with cache writes and RMS scaling](../../results/inference/cuda/kernels/), packed QKV and gate/up projections |
| Verification allocator peak | 654.4 MiB | 1,416.7 MiB |
| Search time including load | 247.4 s | 256.4 s |
| Full selection | [Metal](../../results/inference/metal-cache/selection.json) | [CUDA](../../results/inference/cuda/selection.json) |

The search tested all screening survivors on verification, then rebuilt and confirmed the selected plan on every tuning and verification prompt. A separate audit tested that fixed plan once before activation. The diagnostic profile synchronizes stages for a small sample of individual prompts. Allocator peaks can include both runners and exclude memory held outside the framework.

### Opening a workload directory

A [separate launch](../../results/inference/metal-start/launch.json) used the two short examples from the [workload directory guide](guide.md#automatic-routing-on-apple-silicon) on the M1 Pro. The first launch selected a batch-one and a batch-four plan. It checked 363 and 228 generated IDs respectively. The burst example passed all 16 keyword checks. Neither example had a final audit split.

| Launch | Time to first successful health check |
|---|---:|
| From an empty deployment directory | 148.9 s |
| Same inputs with saved releases | 13.7 s |
| Reopen the directory by name | 11.3 s |

Each launch ran in a new process with shadow checks on. The last two recovered the original release IDs. Calls with one, four, two and one prompts used the expected routes and matched serial generation on all three launches. The process then released its port. Each number is one observation, including Python startup, model load and local checks. The first launch also ran both searches. The model files were already present.

### Moving from a Tesla T4 to an M1 Pro

The [retarget command](guide.md#moving-a-deployment-to-a-new-machine) opened a private copy of the actual [T4 release](../../results/inference/cuda/selection.json) on the Mac. The byte digests of the Qwen checkpoint and [24 checked prompts](../../examples/inference/checked.jsonl) matched the originals. It retained FP16, full score checks, the 75% quality floor, the 3% minimum time saving and the 1,600 MiB allocator limit. The hardware, operating system, engine version, framework and file paths changed. The CUDA compiler candidate was skipped on Metal.

The [Metal search](../../results/inference/metal-retarget/selection.json) rejected all four candidates. The best verification result saved 2.2%, below the required 3%. **It activated serial MLX-LM.** The reference passed 8/8, 7/8 and 7/8 answer checks on the three splits. The [first launch](../../results/inference/metal-retarget/launch.json) took 60.0 seconds through the first health response, including 50.4 seconds of loading and tuning. The next launch returned the same release in 3.9 seconds. Both returned Berlin on a separate capital question. `ensure` reused it. The original Colab paths were absent, so rollback failed before a hardware check.

The [independent check](../../results/inference/metal-retarget/independent.json) matched all 551 generated IDs on the same 12 Dolly questions as the [T4 holdout](../../results/inference/cuda/independent.json), against a separate local MLX-LM load. Each backend was compared to its own reference. This tests a transfer with multiple simultaneous changes. A device-only change is covered separately by a simulated identity test.

### Updating a running deployment

The [earlier M1 Pro](../../results/inference/metal/runtime/reload.txt) and [T4](../../results/inference/cuda/runtime/reload.txt) integration tests each started with Qwen and swapped the checkpoint symlink to SmolLM2. The next call required a fresh search and the same answer as the new model’s own serial implementation. A deliberately impossible quality rule blocked the next update. Each test then refused a stale rollback, revalidated a compatible configuration and rolled back successfully. A [second Mac test](../../results/inference/metal/runtime/launch.txt) verified automatic retuning after a workload change with no incoming requests. An invalid update blocked inference with HTTP 503. Restoring the valid workload restored the same answer. These tests use temporary state. [Run the same checks](architecture.md#testing-a-deployment) on a supported device.

The [two-client launcher test](../../tests/test_start_live.py) on the M1 Pro also changed the checkpoint while the service was idle. Before the next request, the server selected a new release for SmolLM2 and kept the same queue settings. It returned HTTP 503 on a subsequent invalid workload, then served the same answer after the workload was restored.

## Correctness and task quality

1. Every timed answer must match serial stock in token IDs, decoded text, finish reason, prompt length and order.
2. A fresh untimed replay compares the entire vocabulary vector at each step against an eager reference driven by verified tokens. The selected Metal engine compares raw logits in the model dtype. CUDA compares raw logits represented in FP32. A digest over the values detects changes. Expensive score inspection stays outside timed generation.
3. A [separate script](../../scripts/verify_generation.py) loads the unmodified frameworks independently and checks the returned answers. [MLX-LM](../../results/inference/metal-cache/independent.json) matched 48 prompts and 2,304 IDs. [Transformers](../../results/inference/cuda/independent.json) matched 12 prompts and 551 IDs. The score checks covered 350,060,544 and 83,716,736 values respectively, counting the distinct prompts once.
4. The [T4 selection workload](../../examples/inference/checked.jsonl) included simple keyword checks. Stock and the selected plan passed 8/8, 7/8 and 7/8 across the three splits, each above the 75% requirement. These checks do not establish factual accuracy on unlabeled Dolly questions.

### Short questions with keyword checks

The frozen Apple batch plan also ran [48 additional questions](../../examples/inference/facts.jsonl) with a 24-token cap, four at a time. This was an exploratory follow-up. The scores were known before timing and the plan was not retuned. An independent [MLX-LM load](../../results/inference/metal-cache/runtime/facts.json) confirmed all 674 generated IDs. Both systems passed **38 of 48** checks. A reply can contain the expected keyword and still be wrong.

| Control | Mean per group | p95 per group | Warm time per passing answer | Time saved | 95% interval |
|---|---:|---:|---:|---:|---:|
| Serial MLX-LM | 376.0 → 297.5 ms | 426.2 → 330.1 ms | 118.7 → 93.9 ms | 20.9% | 18.7–22.9% |
| Generated kernels disabled | 358.9 → 299.5 ms | 399.3 → 337.2 ms | 113.3 → 94.6 ms | 16.6% | 15.3–18.3% |

The selected plan took less time in all 72 pairs against each control. First-ID p95 rose from 41.1 to 124.6 ms against serial. All 102,404,864 vocabulary values matched in the score replay. The [native batch control](../../results/inference/metal-cache/labeled/batch-73.json) changed token IDs and text on line one and was excluded.

The [deadline calculator](guide.md#measure-passing-answers-under-a-deadline) counts each prompt only if it passes and the whole group finishes in time. The illustrative 500 ms limit counted all 228 passing replies across 288 attempts for each plan. At a tighter 300 ms limit selected after timing, 126 passing replies arrived on time on the selected plan and none on serial. At 250 ms neither plan delivered a passing reply in time. The denominator in time per passing answer is the number of passing replies within the limit. The numerator includes **all** elapsed generation time.

[Inspect the paired runs](../../results/inference/metal-cache/labeled/) or [repeat the comparison](#time-the-keyword-questions).

### Review sentiment

A [separate search](reviews.md) used exact labels from the Yelp subset of UCI Sentiment Labelled Sentences. On 128 reviews excluded from selection, both the reference and the optimized model passed **103 of 128** labels. They got 63/64 negative reviews and 40/64 positive reviews right. Both passed the 75% overall rule. A separate check requiring 75% on **each class** fails.

| M1 Pro · 4 reviews | Mean per call | p95 per call | Warm time per correct label |
|---|---:|---:|---:|
| Serial MLX-LM | 252.1 ms | 275.4 ms | 78.3 ms |
| Selected | 196.3 ms | 212.3 ms | 61.0 ms |

Mean time fell 22.1% (95% paired interval 21.2–23.0%). Against the same engine with the generated kernels disabled the time reduction was 3.3% (0.9–5.3%). First-ID p95 for the whole group rose from 60.7 to 187.4 ms. The [full comparison](reviews.md#observed-results) includes the controls, timing protocol, class counts and source attribution.

### Answers from supplied passages

The [extraction test](../../examples/inference/extractive.py) asks for a short answer to a question about a supplied passage. The data come from the `closed_qa` portion of Dolly. The selection is restricted to questions ending in a question mark, with a 2–36 character answer that occurs verbatim in the passage and does not appear in the question. A fixed hash order selects 96 distinct questions and passages. The prompt includes two synthetic examples. This filtered sample measures a narrower task than the full dataset.

The [Mac batch-four release](../../results/inference/metal-cache/extractive/) processed 24 groups of four with a 24-token limit. The exact-match rule ignores surrounding whitespace and preserves case and punctuation. The 75% floor was fixed before running this additional test. No prompts were revised after the run.

An earlier attempt was stopped as the process approached 10 GiB. A [one-call diagnostic](../../results/inference/metal/extractive/memory.json) found 534 MiB of active MLX arrays and 1,031 MiB of unused buffers retained for reuse. The original plans completed the check with an external 96 MiB cache limit. No partial measurements entered a result.

The new Metal engine applies a [96 MiB free-buffer limit](architecture.md#reusable-memory-on-metal) around its own operations. The independent MLX-LM load sets the same buffer limit directly. With the retuned batch plan, all [48 shadow calls](../../results/inference/metal-cache/extractive/allocator.json) matched, once in original order and once in reverse group order. Active allocation was 534.4 MiB after the first call and 534.4 MiB after the last. Its peak during calls was 1,017.1 MiB. The maximum retained cache observed at the measured boundaries was 16.0 MiB. The [macOS process samples](../../results/inference/metal-cache/extractive/process-samples.json) recorded a 1,285.3 MiB high including loading. The process and MLX use different accounting. Neither measurement captures every transient allocation.

A [second monitored process](../../results/inference/metal-cache/extractive/repeat/) ran the published memory command on the same workload and release. The 48 calls matched again. Active allocation at the first and last calls was 534.4 MiB, the per-call peak reached 1,006.4 MiB and the highest sampled process footprint was 1,288.0 MiB. This repeat checks the memory behavior on the same inputs.

The independent MLX-LM load passed **42 of 96** checks. The selected model passed **42 of 96**. All 877 generated IDs and all reply fields matched. The reference missed the quality floor, so the replay stopped before timing.

[Reproduce the extraction check](#check-short-answers-against-passage-labels).

### Support routing

The [routing example](../../examples/inference/routing.py) takes all 40 test messages from each of four [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) classes. It asks for one letter naming a request to cancel a transfer, change a PIN, report a missing card or close an account. The output limit is four tokens. Scoring requires an exact match after trimming whitespace. The minimum was fixed at 75% before either replay.

<!-- routes:start -->

| Device | Correct, reference | Correct, optimized | Replies matched | 75% quality floor |
|---|---:|---:|---:|---|
| [M1 Pro](../../results/inference/metal-cache/routing/) | 39 / 160 | 39 / 160 | 160 / 160 | Failed |
| [T4](../../results/inference/cuda/routing/) | 79 / 160 | 79 / 160 | 160 / 160 | Failed |

<!-- routes:end -->

The [exploratory follow-up](../../examples/inference/routing_followup.py) used the same four intents and a new instruction with one illustrative message and a named queue per intent. This was designed **after** seeing the first result. It hash-samples 16 other examples per intent from the training partition, excluding duplicate messages and normalized matches to the test partition. The model had no further training. The floor, exact-match rule and token cap stayed fixed. The inputs changed, so the two samples cannot isolate the effect of the new wording.

<!-- followup:start -->

| Device | Correct, reference | Correct, optimized | Replies matched | 75% quality floor |
|---|---:|---:|---:|---|
| [M1 Pro](../../results/inference/metal-cache/followup/) | 31 / 64 | 31 / 64 | 64 / 64 | Failed |
| [T4](../../results/inference/cuda/followup/) | 27 / 64 | 27 / 64 | 64 / 64 | Failed |

<!-- followup:end -->

Both tests ran after selecting the releases. A failed `check` never changes the active pointer. For a routing deployment, include the quality requirements in `optimize` itself. Reference equivalence alone cannot make an inaccurate model suitable.

## Failed comparisons

- **Native MLX-LM batching.** The [batch-four control](../../results/inference/metal-cache/batch-73.json) changed token IDs and text on the first fresh call. It supplies no eligible timing. The separate same-engine comparison above controls for the effect of batching.
- **Inductor.** Transformers with a static cache and `torch.compile` using Inductor, `mode="reduce-overhead"`, `fullgraph=True` and `dynamic=False` returned the same IDs and text in the [48-token run](../../results/inference/cuda/compile-73.json). Its score vector differed on 539 of 551 steps. The selected configuration had zero differing steps. The comparison failed the score requirement. In a [separate 96-token run](../../results/inference/cuda-long/compile-73.json) the control also changed an answer.
- **Token-only screening.** An [earlier batch-four CUDA release](../../results/inference/cuda-tokens/) passed token validation on the initial prompts, then changed text and token IDs on line 12 of a fresh replay. It is excluded from the successful examples. Full score comparison is the default. Any finite replay can miss differences on future requests.

## Reproduce

Start from the [installation instructions](guide.md#installation) and use a fresh checkout or fresh output paths. Commands below assume the project root and an active virtual environment. They download the inputs only when absent. The GPU search is empirical and another run can choose a different plan.

```sh
python examples/inference/fetch.py qwen
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export TORCHINDUCTOR_COMPILE_THREADS=1
```

**Apple silicon** used Python 3.12.8, MLX 0.33.0, MLX-LM 0.32.2 and Transformers 5.27.1.

```sh
python examples/inference/public_workload.py --out local/mac \
  --batch 4 --tokens 48 --offset 256 --seal
python examples/inference/public_workload.py --out local/fresh \
  --batch 4 --tokens 48 --offset 512
kernellab optimize --model assets/Qwen2.5-0.5B-Instruct \
  --gpu auto --precision q4 --workload local/mac/sealed.jsonl \
  --max-peak-mib 1024 --rounds 2 --verify-all
```

For [single requests on the Mac](#single-requests-on-the-m1-pro), use a separate state directory.

```sh
python examples/inference/public_workload.py --out local/interactive-check \
  --batch 1 --tokens 48 --offset 1024
state=local/interactive
kernellab optimize --state "$state" --model assets/Qwen2.5-0.5B-Instruct \
  --gpu auto --precision q4 --workload examples/inference/checked.jsonl \
  --max-first-token-ms 150 --max-p95-ratio 1 --max-peak-mib 1024 \
  --min-quality 0.75 --verify-all --rounds 2
fresh=local/interactive-check/audit.jsonl
python -m scripts.verify_generation --state "$state" --workload "$fresh" \
  --output local/interactive-check/direct.json
for seed in 73 110 147; do
  for control in serial no-kernels; do
    kernellab check --state "$state" --workload "$fresh" --against "$control" \
      --rounds 2 --seed "$seed" --output "local/interactive-check/$control-$seed.json"
  done
done
python -m scripts.summarize_inference local/interactive-check/serial-*.json
```

**NVIDIA** used Python 3.13.18, PyTorch 2.14.1+cu130, Triton 3.8.0 and Transformers 5.24.1. A [Colab notebook](../../examples/inference/colab.ipynb) walks through this search and a fresh replay. Set `extra_checks` to true in the optional cell to compare against both compiler backends, disable generated kernels and disable packing when applicable. The extra comparisons use additional runtime and default to off.

```sh
python examples/inference/public_workload.py --out local/fresh \
  --batch 1 --tokens 48 --offset 768
kernellab optimize --model assets/Qwen2.5-0.5B-Instruct \
  --gpu auto --precision fp16 --workload examples/inference/checked.jsonl \
  --rounds 2 --min-quality 0.75 --max-peak-mib 1600 --include-compile --verify-all
```

**Either device.** Choose controls applicable to the active plan. An ineligible control writes its failure record and returns a nonzero exit code. The selected deployment never changes during a replay.

```sh
trace=local/fresh/audit.jsonl
python -m scripts.verify_generation --workload "$trace" --output local/direct.json
for seed in 73 110 147; do
  for control in serial no-kernels; do
    kernellab check --workload "$trace" --against "$control" --rounds 2 \
      --seed "$seed" --output "local/$control-$seed.json"
  done
done
python -m scripts.summarize_inference local/serial-*.json
python -m scripts.summarize_inference local/no-kernels-*.json
```

**Additional controls** on the corresponding hardware.

```sh
# Mac
python -m scripts.verify_generation --workload examples/inference/facts.jsonl --output local/facts.json
python -m scripts.http_replay --workload "$trace" --window-ms 5 --output local/http.json
kernellab check --workload "$trace" --against batch --output local/batch.json

# T4
for seed in 73 110 147; do
  kernellab check --workload "$trace" --against no-packing --seed "$seed" \
    --output "local/no-packing-$seed.json"
  python -m scripts.compile_control --workload "$trace" --seed "$seed" \
    --output "local/cudagraphs-$seed.json"
done
kernellab check --workload "$trace" --against compile --output local/compile.json
```

**Routing** requires PyArrow only for reading the public data. Use `--batch 4` on the Mac and `--batch 1` on the T4.

```sh
python -m pip install pyarrow
python examples/inference/routing.py --batch 4 --out local/routing.jsonl
python -m scripts.verify_generation --workload local/routing.jsonl \
  --output local/routing-independent.json
kernellab check --workload local/routing.jsonl --min-quality 0.75 \
  --output local/routing-check.json
```

To reproduce the exploratory follow-up, repeat the three routing commands using `routing_followup.py` for the builder and new input and output paths. The follow-up reads both public partitions to exclude overlaps.

### Time the keyword questions

Use the Apple batch deployment and the `local/facts.json` independent result above.

```sh
d=local/answers
mkdir -p "$d"
trace=examples/inference/facts.jsonl
for seed in 73 110 147; do
  controls="serial no-kernels"
  if [ "$seed" = 110 ]; then controls="no-kernels serial"; fi
  for control in $controls; do
    kernellab check --workload "$trace" --min-quality 0.75 --against "$control" \
      --rounds 2 --seed "$seed" --output "$d/$control-$seed.json"
  done
done
python -m scripts.deadline --workload "$trace" --independent local/facts.json \
  --deadline-ms 500 "$d"/serial-*.json
python -m scripts.replay_report --workload "$trace" --output "$d/answers.html" \
  "$d"/serial-*.json "$d"/no-kernels-*.json local/facts.json
kernellab check --workload "$trace" --min-quality 0.75 --against batch \
  --rounds 2 --seed 73 --output "$d/batch.json"
```

The last command exits with status 2 if the native batch control changes an answer.

### Check short answers against passage labels

These commands run the separate Mac extraction check on the saved batch-four plan. The reference must meet the same 75% floor before the timing comparison can proceed. The [measurement guide](guide.md#reading-memory-measurements) explains the monitor and the two different memory limits.

```sh
python examples/inference/extractive.py --out local/extractive.jsonl
python -m scripts.sample_footprint --workload local/extractive.jsonl \
  --passes 2 --limit-mib 2400 --output local/allocator.json --samples local/process.json
python -m scripts.verify_generation --workload local/extractive.jsonl \
  --output local/extractive-direct.json
kernellab check --workload local/extractive.jsonl --against serial \
  --min-quality 0.75 --rounds 2 --seed 73 --output local/extractive-serial.json
```

### Compare the two Mac deployments

Start with the two Apple searches above in `.kernellab` and `local/interactive`. Run this block in Bash. This replay uses one trace in two arrangements. The recorded [two-configuration results](#same-questions-under-both-mac-configurations) used the previous Mac release. The public workload builder preserves the order and output limits when it separates each four-request call.

```sh
python examples/inference/public_workload.py --out local/cross \
  --batch 4 --tokens 48 --offset 1280 --individual
for shape in individual audit; do
  for size in 1 4; do
    state=.kernellab
    if [ "$size" = 1 ]; then state=local/interactive; fi
    python -m scripts.verify_generation --state "$state" \
      --workload "local/cross/$shape.jsonl" --output "local/cross/$shape-direct-b$size.json"
  done
done
for seed in 73 110 147; do
  order="individual audit"
  if [ "$seed" = 110 ]; then order="audit individual"; fi
  for shape in $order; do
    case "$shape" in
      individual) a=local/interactive; b=.kernellab ;;
      audit) a=.kernellab; b=local/interactive ;;
    esac
    python -m scripts.compare_releases --state "$a" --control-state "$b" \
      --workload "local/cross/$shape.jsonl" --seed "$seed" --rounds 2 \
      --output "local/cross/$shape-$seed.json"
  done
done
python -m scripts.summarize_inference local/cross/individual-[0-9]*.json
python -m scripts.summarize_inference local/cross/audit-[0-9]*.json
```

### Replay a mix of requests over HTTP

The [automatic server](guide.md#automatic-routing-on-apple-silicon) requires compatible plans. The commands below use a batch-one and batch-four pair from the two Apple searches. Use a new output directory each time.

```sh
python examples/inference/public_workload.py --out local/mixed \
  --batch 4 --tokens 48 --offset 1536 --mixed
d=local/mixed
python -m scripts.mixed_replay --single-state local/interactive \
  --workload "$d/mixed.jsonl" --window-ms 5 --seed 731 --output "$d/http.json"
python -m scripts.verify_generation --state local/interactive \
  --workload "$d/mixed.jsonl" --output "$d/direct-b1.json"
python -m scripts.verify_generation --state .kernellab \
  --workload "$d/mixed.jsonl" --output "$d/direct-b4.json"
python -m scripts.summarize_mixed "$d/http.json" \
  --single "$d/direct-b1.json" --burst "$d/direct-b4.json"
```

The [client](../../scripts/mixed_replay.py) starts its own loopback server, makes the calls and shuts it down. The trace must include both single requests and full bursts. For labeled tasks, add `--min-quality` to the replay. The [summarizer](../../scripts/summarize_mixed.py) verifies the two independent checks, replay order, measured routes, raw score coverage and source hashes. It works on a CPU with the same code and existing JSON records.

### Verify saved records without a GPU

```sh
python -m scripts.inference_results
python -m scripts.summarize_inference results/inference/cuda/no-kernels-*.json
d=results/inference/metal-cache-mixed
python -m scripts.summarize_mixed "$d/http.json" \
  --single "$d/direct-b1.json" --burst "$d/direct-b4.json"
python -m unittest discover
```

The verifier checks the input fingerprints, selected plans, generated sources, confirmation counts, linked releases, raw timing totals, pair ordering and regenerated offline report. It checks the consistency of the published evidence. Recomputing the outputs requires a GPU and the original model.

## Earlier runs

These records use earlier runtime versions. None of their measurements enter the current estimates. The [previous Mac release](https://github.com/grewalsk/kernellab-eval/tree/3ca590b3726eeeeedc8aad25e69fb3d82853baf2) used the same question sets. The allocator policy, kernel selections and machine load can differ, so changes across releases cannot be assigned to one cause. Concurrent GPU work was present during the earlier measurements. One Mac run was rejected after a packaging test changed file metadata. The checkpoint hashes were checked and the run was repeated with stable files.

| Record | Workload | Outcome |
|---|---|---|
| [Previous Mac batch plan](../../results/inference/metal/) | Four prompts, offset 512 | 49.8% less time than serial, 19.9% less than the same engine with generated kernels disabled |
| [Previous Mac single plan](../../results/inference/metal-single/) | One prompt, offset 1024 | 8.8% less time than serial, 6.3% less than the same engine with generated kernels disabled |
| [Previous mixed server](../../results/inference/metal-mixed/) | One or four prompts, offset 1536 | Automatic routing used 17.0% less time than the fixed single plan and 20.0% less than the fixed batch plan |
| [M1 Pro](../../results/inference/metal-replay/) | Qwen Q4, four prompts, 48-token cap, offset 0 | 42.7% less time than serial and 21.6% less than the same engine without generated kernels across three processes |
| [T4](../../results/inference/cuda-replay/) | Qwen FP16, single prompt, 48-token cap, offset 0 | 69.4% less time than eager, 8.0% less than the same engine without generated kernels |
| [Longer generations](../../results/inference/cuda-long/) | Qwen FP16, single prompt, 96-token cap, offset 128 | 1,038 matched IDs and 71.3% less time than eager |
| [Second model](../../results/inference/cuda-smol/) | SmolLM2-135M FP16, single prompt, 48-token cap, offset 0 | 545 matched IDs and 82.1% less time than eager |

### Same questions under both Mac configurations

In the previous version, the two saved Q4 configurations ran on [48 more Dolly questions](../../results/inference/metal-cross/). Each prompt appeared once alone and once in a group of four. The input order, 48-token limit, weights and precision were fixed. This comparison used no further tuning. The paired control was the other optimized configuration. Serial MLX-LM supplied the reference answers.

| Arrivals | Configuration | Mean finish | p95 finish | p95 first token |
|---|---|---:|---:|---:|
| Individual | Single-request | 212.7 ms | 240.3 ms | 36.8 ms |
| Individual | Batch-four | 301.5 ms | 319.9 ms | 41.0 ms |
| Four together | Single-request | 840.7 ms | 896.4 ms | 38.3 ms |
| Four together | Batch-four | 534.4 ms | 542.1 ms | 125.4 ms |

- On individual requests the single-request plan used 29.4% less time than the other plan. Its 95% interval for time saved was 28.4% to 30.4%. It was faster in 286 of 288 pairs.
- On four-request bursts the batch-four plan used 36.4% less time than the other plan. Its 95% interval for time saved was 35.9% to 36.9%. It was faster in 72 of 72 pairs.

All 2,302 token IDs and 349,756,672 vocabulary values matched the reference for each configuration in each arrangement. Independent MLX-LM loads also matched every reply. The paired trials used three processes per arrangement, two passes per process and reversed runner order on each input. The estimates describe each arrangement separately. They exclude the cost of loading or switching configurations. The plans differ in kernels, attention, cache layout and maximum batch size, so this comparison cannot isolate a single mechanism.

## Inputs and credits

The [public workload builder](../../examples/inference/public_workload.py) selects context-free questions in fixed hash order from [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The [routing builder](../../examples/inference/routing.py) selects and formats a four-category subset of [PolyAI BANKING77](https://huggingface.co/datasets/PolyAI/banking77), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The builders pin source revisions and verify file digests. The [review workload](reviews.md) uses the Yelp subset of UCI Sentiment Labelled Sentences under CC BY 4.0. The repository includes builders, measurements and the binary labels of 128 original and 256 additional reviews in replay order. It omits downloaded text corpora and model weights.

The experiment design used the experimental-design skill described by T. Kassis, V. Agarwal, Y. He, D. Patel and A. M. Brueckner in [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). The measurements are from the runs recorded here.
