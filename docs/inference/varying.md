[KernelLab](../../README.md) / Inference / Changing traffic

# Serving one caller and eight callers on the same endpoint

**The switching policy missed the preset threshold.** It took 10.3% less wall time than the fixed single-request plan. It took 0.4% less than the fixed batch plan. The target was at least 3% less time against both with no higher overall p95. The fixed batch plan delivered 410 correct replies within 500 ms. Switching delivered 353.

The server selected between the two earlier client releases using only requests that had already arrived. It used the single-request plan for all 384 isolated requests and the batch-four plan for 96 groups of four during the busy periods. The fixed batch plan used the same group sizes, including 384 one-prompt calls through the batch engine.

[Setup](guide.md#changing-client-load) · [Raw measurements](../../results/inference/metal-queue/varying/) · [Design before measurement](https://github.com/grewalsk/kernellab-eval/blob/55d2a2e180349ee6627d5e8d6d0c8525b4f612d1/docs/inference/varying.md) · [Reproduce](#reproduce-the-checks)

The [measured router](https://github.com/grewalsk/kernellab-eval/tree/00e22304326d5ad14ede10c35dc47613b92b2c85) paired batch sizes one and four. The verifier pins the full original request record. The later option to pair two different batch-one plans has separate functional tests and no speed claim here.

## Complete HTTP replies

Every policy processed 256 distinct reviews three times, in four alternating phases per pass. The full-run rows include all 768 replies per policy. The other rows separate the same observations by client count. Wall time sums the measured intervals, including queueing, generation, transport and reading the response. Request p95 measures individual client latency.

| Clients | Policy | Wall time | Request p95 | Correct within 500 ms |
|---|---|---:|---:|---:|
| Full run | Fixed single | 93.59 s | 1,021.7 ms | 349 / 768 |
| Full run | Fixed batch | 84.31 s | 835.8 ms | 410 / 768 |
| Full run | Automatic | 83.94 s | 830.6 ms | 353 / 768 |
| 1 | Fixed single | 46.92 s | 135.1 ms | 330 / 384 |
| 1 | Fixed batch | 48.95 s | 149.8 ms | 330 / 384 |
| 1 | Automatic | 45.77 s | 135.6 ms | 330 / 384 |
| 8 | Fixed single | 46.67 s | 1,039.5 ms | 19 / 384 |
| 8 | Fixed batch | 35.35 s | 854.6 ms | 80 / 384 |
| 8 | Automatic | 38.17 s | 835.3 ms | 23 / 384 |

The same 218/256 reviews passed on every policy. The model correctly labeled 126/128 negative and 92/128 positive reviews. The latter is 71.9%, below a hypothetical 75% per-class requirement. All three policies passed the predeclared overall requirement. There were 654 correct and 114 incorrect timed replies per policy.

All 2,304 timed responses matched their reference text, token IDs, stop reason and prompt length. The separate MLX-LM loads matched all 512 generated IDs on these 256 prompts for each plan. An independent greedy forward loop reproduced the review labels, correctness flags and generated lengths. Across 685 distinct route and ordered group combinations including warmups, every one of the 394,121,984 vocabulary values matched. Checks used log probabilities for stock and raw scores for compiled generation.

## Variability and setup

Other GPU work ran on the Mac during this follow-up. The fixed batch plan took 22.33, 31.45 and 30.53 seconds in the three passes. The switching policy took 27.22, 27.98 and 28.74 seconds. The fixed batch plan was faster on the first pass. Switching was faster on the other two. These data do not establish a consistent improvement over the fixed batch plan. Timing differences between this experiment and the [earlier fixed client experiment](queued.md) also reflect different workloads and machine conditions.

The warm timings exclude the two original searches, which took 265.8 seconds for one caller and 311.1 seconds for eight. Both shared the same model weights in this test. Peak measured allocation was 725.2 MiB across the timed groups. Sampled process footprint reached 1,180.2 MiB including loading and checking. The sampling interval can miss short spikes.

The [live startup check](../../results/inference/metal-queue/varying/paired.json) also sent explicit arrays of one through five prompts, eight concurrent requests and a chat request through the local service. Shadow validation compared replies with the serial reference. That check is separate from the timed replay.

## Design recorded before generation

The fixed [eight-client plan](queued.md) ran faster with eight callers and slower with one. The separate one-client search selected serial inference. Can the same endpoint use both validated configurations, without making an isolated request wait for the batching window?

- Freeze the existing Qwen Q4 deployments on the M1 Pro. Use the one-client release `b859c5d5edbb4c5484eb164d73386411` and eight-client release `3b3562c0610c4613859e8fa4981e5d7f`. They have the same model, input file, engine revision, quality rules, memory and latency settings. Keep both runners resident for every arm.
- Alternate one and eight independent loopback callers in four phases of 64 requests each. Each caller waits for a complete answer before submitting the next request. The changing policy can see only queued requests, never the phase label, future arrivals or target answer. Serve lone requests immediately. With other compatible requests already pending, allow up to the existing 5 ms window to form a complete group of four. If a full group cannot be formed, run one request. The two controls use the original queue with a fixed one-client or fixed eight-client plan.
- Use the next 128 reviews per class in the existing [public UCI Yelp partition](reviews.md). Keep the same prompt, six-token cap and exact checks. The salt `varying` determines order. Exclude all 480 earlier reviews. The SHA-256 of the 256 new single-request lines is `0c1a362dd84ef4ff136c66b035bc942d8e82e0cde8fd32fcc50280c503635bc4`.
- Use three passes. Shuffle the same 256 prompts for each pass with Python random seed 739. Start with one caller in passes one and three, eight in pass two. Rotate the order of the three policies each pass, starting with single, burst and varying. Use one warm endpoint per policy per pass, including all four phases without restarting. Warm each endpoint with eight requests before its first measured phase. No cache reuse between requests.
- Count every timed request. For each phase measure wall time from the first client send through the final full reply. Sum phase times and report request p95 over the whole trace and by load. Exclude setup, warmup and client thread creation. Report correct replies within 500 ms and class accuracy. One request is one review. Three timings per review do not increase the independent sample size.
- Verify the fixed plans against separately loaded MLX-LM and confirm all HTTP replies. Replay the scores for each distinct ordered group and route against serial generation. Require exact agreement, at least 75% accuracy overall, no hidden fallback, a measured allocator peak under 1,024 MiB and a 2,400 MiB process stop. A win needs at least 3% less total time than **each** fixed policy with no higher overall p95 than either control. Report any tradeoffs or failures. Keep the first complete replay. If a bug prevents completion, document and fix it before running again.
- This is a follow-up on one machine and a deliberately balanced schedule. No estimate of production utilization, annual savings or performance on another model is implied.

## Reproduce the checks

### Read the archived results on CPU

From the repository root, the first command validates the independent labels, ordered groups, timers, score checks, source files and process record. The second command verifies the offline explorer and both saved plans. A different `--deadline-ms` changes only the count of correct replies received in time.

```sh
python -m scripts.varying_results results/inference/metal-queue/varying --deadline-ms 500
python -m scripts.inference_results
```

### Run on Apple silicon

Install the [Metal dependencies](guide.md#installation) and fetch the Qwen checkpoint. The [workload generator](../../examples/inference/reviews.py) downloads a public UCI archive, verifies its digest and writes separate splits to a local directory. Use a fresh state path. The launcher profiles twice and serves from both releases. Stop it with Ctrl-C before measuring.

```sh
base=local/new-comparison
python examples/inference/reviews.py --batch 1 --varying --out "$base"
kernellab-start --model assets/Qwen2.5-0.5B-Instruct --gpu metal --precision q4 \
  --state "$base/state" --workload "$base/selection.jsonl" --varying-clients 8 \
  --batch-window-ms 5 --max-batch 4 --max-peak-mib 1024 --verify-all \
  --min-quality 0.75 --max-p95-ratio 1 --rounds 2 --shadow
```

A new search can produce other plans. The comparison below specifically checks a one-client search retaining stock and an eight-client search selecting a fresh-cache, batch-four plan with generated kernels. Keep the measured results even if the same combination does not qualify again. The HTTP measurement starts its own server with shadowing off. Each output uses a new filename.

```sh
for role in single burst
do
  python -m scripts.verify_generation --state "$base/state/$role/traffic" \
    --workload "$base/varying.jsonl" --output "$base/$role.json"
done

python -m scripts.varying_labels --model assets/Qwen2.5-0.5B-Instruct \
  --workload "$base/varying.jsonl" --output "$base/labels.json"
python -m scripts.sample_footprint --state "$base/state" \
  --workload "$base/varying.jsonl" --varying-clients "$base/single.json" "$base/burst.json" \
  --limit-mib 2400 --output "$base/requests.json" --samples "$base/process.json"
python -m scripts.varying_results "$base"
```

The replay uses a shared model with the two layouts already prepared. Each fixed control borrows one validated runner and uses its regular dispatch queue. The changing policy uses the [live router](../../kernellab_varying.py). The [HTTP harness](../../scripts/varying_replay.py) rejects unplanned fallback, missing requests or changed replies. The [forward-pass check](../../scripts/varying_labels.py) reconstructs a fresh cache for each review. It compares exact class vectors and generated lengths, including the stop token, without invoking KernelLab’s generation code.

The public label source is Kotzias (2015), [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604), UCI Machine Learning Repository, CC BY 4.0. The repository contains timing records and correctness indicators. It omits the review text.
