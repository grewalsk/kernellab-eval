[KernelLab](../../README.md) / Inference / Selecting for independent clients

# Selecting a plan for concurrent requests

With eight clients, the selected plan used **18.6% less wall time** than serial MLX-LM on 256 new reviews. Per-request p95 went from **612.5 to 448.4 ms**. The plan met the predeclared time, latency and correctness requirements.

The [previous plan](clients.md) was selected on arrays of four reviews. It kept separate HTTP requests apart. On the same 256 reviews, the new plan used 24.9% less time than that deployment at eight clients. Its p95 went from 646.4 to 448.4 ms. With **one client**, the same plan used 19.3% more time than serial. Its p95 went from 69.6 to 86.6 ms.

The answer labels were identical across all three configurations. The model got **201 of 256** reviews right (78.5%). It classified 127/128 negative reviews (99.2%) and 74/128 positive reviews (57.8%) correctly. The model passed the 75% overall requirement. A separate requirement of 75% on each class would fail. Of its **55 errors**, 54 were positive reviews labeled negative.

[Selection and timing records](../../results/inference/metal-queue/) · [Design recorded before the run](https://github.com/grewalsk/kernellab-eval/blob/e669e649fc2684fff0c6883e925ce71318f4190f/docs/inference/queued.md) · [Run the client tuner](guide.md#selecting-for-a-client-load)

## HTTP measurements

Each client sent one review at a time to a local server, waited for the entire JSON response and sent the next one. Each row covers **768 responses** over three passes through the same 256 held-out reviews. Each pass had the same 201 correct labels. The aggregate time includes all 603 correct and 165 incorrect replies, including late replies. The final two columns count correct labels returned within **500 ms** of their individual request.

| Clients | Configuration | Wall time | Replies/s | Request p95 | Correct in time | Correct in time/s |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Serial MLX-LM | 51.05 s | 15.04 | 612.5 ms | 50 | 0.98 |
| 8 | Array plan | 55.39 s | 13.87 | 646.4 ms | 15 | 0.27 |
| 8 | Client plan | 41.58 s | 18.47 | 448.4 ms | 603 | 14.50 |
| 1 | Serial MLX-LM | 50.18 s | 15.30 | 69.6 ms | 603 | 12.02 |
| 1 | Array plan | 55.65 s | 13.80 | 82.3 ms | 603 | 10.84 |
| 1 | Client plan | 59.87 s | 12.83 | 86.6 ms | 603 | 10.07 |

At eight clients, the selected plan formed 192 groups of 4 in the timed passes. Both controls processed one request at a time. Individual pass times in seconds for the main comparison were 16.924 / 16.875 / 17.250 for serial, 18.678 / 18.255 / 18.453 for the array plan and 13.970 / 13.823 / 13.785 for the client plan. We rotated the order of the three configurations each pass. These runs share a process and repeat the same labels. They cannot establish variability across machines, model revisions or production traffic.

### Changing the client count

The [changing-load test](varying.md) uses the two client releases below on a single endpoint and switches between them as the queue fills.

The one-client row keeps the **eight-client release** fixed. To check what the tuner would deploy for a different load, a [separate integration test](../../results/inference/metal-queue/one/) started with a copy of that release and changed only `--clients 8` to `--clients 1`. The model, device, request file, window, thresholds and answer rules were unchanged. This follow-up used the same machine with other work running. The timings below explain the decision. They are separate from the controlled HTTP comparison.

Four of five candidates missed the 3% minimum improvement during verification. A compiled batch-one plan took 4.0% less time on the initial calls, then **5.0% more time** when tested in the queue. Its p95 rose from 88.3 to 105.2 ms. KernelLab rejected the plan and activated **serial MLX-LM** after the final checks. This release has a batch size of one, so the queue never waits to form a batch.

Reopening with unchanged settings reused the same release ID. An independent load matched all 512 IDs and 201 correct labels on the same 256 reviews. This is a check of deployment behavior. It adds no new test examples. To try it, repeat the [launch command](#repeat-the-deployment-on-apple-silicon) using `--clients 1` after stopping the eight-client server. A running server does not infer new target loads on its own.

### Sensitivity to the deadline

The primary comparison uses total elapsed time and p95. A deadline changes how many correct replies count as on time. Here are the counts out of 768 requests at eight clients. The 450 and 600 ms thresholds are additional sensitivity checks.

| Client deadline | Serial | Array plan | Client plan |
|---|---:|---:|---:|
| 450 ms | 13 | 15 | 572 |
| 500 ms | 50 | 15 | 603 |
| 600 ms | 571 | 519 | 603 |

In the [offline explorer](explorer.html), select **Qwen · M1 Pro · eight clients**. Change the deadline or client count to recompute the rates from individual response times.

### Search and launch cost

The search took **311.1 s**. At eight clients, the aggregate wall time saved per reply was 12.33 ms. A workload of **25,225 similar requests** would offset one search against an already warm serial server. That calculation divides search time by the wall time saved per request. It ignores idle time, server startup, offline replay, changes in load and future searches. It estimates time on this device. Actual cost depends on utilization and pricing.

The first launch reached a successful health check in 324.6 s including the search. Repeating the command with unchanged inputs took 5.25 s. Opening the saved state alone took 10.94 s. These are individual launches. They include a server canary. The timing experiment excluded startup and shadow generation.

## How the plan was selected

The ordinary grouped search chose a plan with an aligned prefix cache. The server keeps prefix state private to each request. For independent clients, the tuner considered plans with a fresh cache at each batch size. The table shows verification through the actual serving queue, before activation, with **no HTTP transport**. Two passes covered 32 verification requests each.

| Maximum batch | Replies/s | Request p95 | Paired serial p95 | Outcome |
|---:|---:|---:|---:|---|
| 4 | 18.31 | 488.5 ms | 501.7 ms | Selected |
| 2 | 18.09 | 458.2 ms | 515.7 ms | Passed |
| 1 | 16.14 | 564.1 ms | 512.1 ms | Missed both time and p95 limits |

The four-way plan completed the same work in less total time than the two-way plan. The two-way plan had a lower p95. Both met their gates. After selection, a separate queue audit on 32 more reviews measured 18.71 replies/s. Its p95 went from 511.2 to 437.8 ms. The live dashboard reports this pre-activation queue audit (14.3% less time). The offline explorer reports the subsequent HTTP test (18.6% less time).

The selected release uses compiled decoding, indexed attention, 128-token cache blocks and [five generated kernels](../../results/inference/metal-queue/kernels/). The HTTP comparison changes the entire plan. It does not isolate the contribution of those kernels.

### Correctness and memory

- A separate MLX-LM load checked each saved deployment against all 256 additional reviews, including all 512 generated IDs, stop reasons, prompt lengths and text. The HTTP replay checked every response against serial inference.
- After timing, both optimized plans replayed every distinct ordered group they had actually dispatched, including warmups. All 391,387,136 vocabulary values matched across 2,576 generated positions and 706 combinations of plan and group. These counts include repeated prompts.
- An [additional greedy pass](../../scripts/independent_reviews.py) loaded the pinned model, started each prompt with an empty cache and chose tokens by argmax without the MLX-LM generation helper. It reproduced each answer's success or failure and token count for both the earlier 128 and the additional 256 reviews. It shares the model implementation and quantization. The [record](../../results/inference/metal-queue/label-check.json) contains the confusion matrices and hashes of both label sequences.
- The client plan peaked at 978.0 MiB of active allocation during the eight-client trials. The sampled process footprint for the full comparison peaked at 1,289.3 MiB. See [memory measurements](guide.md#reading-memory-measurements) for the difference.

During export, the source check rejected an older copy of the client tuner on the export script’s import path. Repeating the export with the repository source verified the original search and HTTP records. No timing or selection run was repeated.

## Test design

The [prior experiment](clients.md) showed that one caller sending an array and eight independent requests can favor different configurations. This exploratory follow-up uses that observation to change how KernelLab selects a plan. It uses fresh test data. Earlier results remain separate.

- Use the same M1 Pro, Qwen2.5-0.5B-Instruct Q4, original Yelp prompt, the same 32 tuning, 32 verification and 32 final audit reviews and the same labels. Write one request per line. Use a separate deployment directory. Set eight clients, a 5 ms window, a maximum batch of four, two passes, seed 41, all screening survivors, score equivalence, 75% overall accuracy per split, a 1,024 MiB active allocation limit, at least 3% time savings and at most the serial p95.
- Exclude plans that require a shared prefix between independent requests. Use the fastest surviving configuration per batch width on the grouped verification split. Test each of those through the same server queue used for live requests. Choose the least total wall time across the surviving queue trials. Include total wall time, p95, correctness and memory gates. Rebuild and compare vocabulary scores on the actual observed dispatch groups before activation. Preserve the serial fallback and any deployment failure. Do not rerank based on the final audit.
- Apply the [original partition rule](reviews.md#inputs) to the next 128 examples of each class after the first 224 reviews. Use the salt `clients` to sort these additional 256 reviews. The new workload contains exactly one prompt per line. It is disjoint from all four previous splits. Keep its text out of the repository.
- Check the new deployment and the previous array-selected release separately against MLX-LM on the new 256 reviews. Continue with timing only if every field matches and the 75% overall label floor is met. Report each class as well. Count incorrect answers in all timing totals. The class results do not alter the overall requirement.
- In one process use the selected configuration, the previously selected four-review plan with aligned prefixes and serial MLX-LM. Use the [same closed-loop protocol](clients.md#test-design), with three rotated passes and seed 443. Test eight clients as the main load, with one client as a separate diagnostic. Compare total warm wall time and per-request p95 against both controls. Require all timed outputs to match. After timing, verify exact scores against serial on each distinct ordered group for each optimized configuration. Use the 1,024 MiB allocation limit during inference and a 2,400 MiB external process stop.
- The primary comparison is total time for the 256 replies at eight clients against stock. Call it a speedup at the same quality and latency only if the new configuration reduces aggregate wall time by at least 3%, has no higher p95 and passes the answer and vocabulary checks. Show the rates of correct replies finishing within 500 ms as a separate outcome. Count all timed requests, including late and incorrect ones. Do not extend the claim to a different traffic pattern or model.
- Allow one completed automated selection. Keep failures. If there is an implementation error, record the error and fix it before rerunning. No threshold, sample or prompt changes are allowed in response to results.

| File | SHA-256 |
|---|---|
| Selection | `473c7ddf28e50a1731a3def20f3b09c4f507d01bc1a9981a317f716de7a5f877` |
| Additional requests | `cb6e2925c595f504cb11c5c42491ba9833f5778d67efaf6db717de8cebc1b3d1` |

## Reproduction

### Check the recorded HTTP trials on a CPU

From the repository root, run the verifier and the timing summarizer. Change the last argument to test another response deadline. The checks use the recorded timings and answer comparisons. Running generation again requires the GPU.

```sh
python -m scripts.inference_results
d=results/inference/metal-queue
python -m scripts.traffic_results "$d/requests.json" \
  --selected "$d/selected.json" --prior "$d/prior.json" --deadline-ms 500
```

### Repeat the deployment on Apple silicon

Use the [Apple installation](guide.md#installation). First follow the [ordinary review search](reviews.md#reproduction) through the independent check, leaving the array-selected deployment in `local/reviews/state`. Use a fresh directory for the client plan. Keep the machine free of other GPU work during tuning and measurement.

```sh
python examples/inference/reviews.py --batch 1 --extra --out local/arrivals
kernellab-start --state local/arrivals/server --clients 8 --batch-window-ms 5 \
  --model assets/Qwen2.5-0.5B-Instruct --gpu metal --precision q4 \
  --workload local/arrivals/selection.jsonl --max-batch 4 --max-peak-mib 1024 \
  --min-quality 0.75 --max-p95-ratio 1 --rounds 2 --verify-all --shadow
```

The tuner may select a different plan, retain the serial model or block deployment. Inspect the dashboard and stop with Ctrl-C. The comparison requires two accepted releases on the same device and the additional 256 labeled reviews. The timing program starts its own server with shadow generation disabled. Choose new output paths for any further runs.

```sh
d=local/arrivals
state="$d/server/traffic"
python -m scripts.verify_generation --state "$state" \
  --workload "$d/clients.jsonl" --output "$d/selected.json"
python -m scripts.verify_generation --state local/reviews/state \
  --workload "$d/clients.jsonl" --output "$d/prior.json"
python -m scripts.sample_footprint --state "$state" --workload "$d/clients.jsonl" \
  --compare-clients local/reviews/state "$d/selected.json" "$d/prior.json" \
  --limit-mib 2400 --output "$d/requests.json" --samples "$d/process.json"
python -m scripts.traffic_results "$d/requests.json" \
  --selected "$d/selected.json" --prior "$d/prior.json" --deadline-ms 500
```

To regenerate the label checks independently of the serving runtime, use both pinned workload files. This command compares the new greedy predictions to the **published** records.

```sh
python -m scripts.independent_reviews --model assets/Qwen2.5-0.5B-Instruct \
  --original local/reviews/replay.jsonl --additional local/arrivals/clients.jsonl \
  --output local/arrivals/greedy.json
```

The [data source and license](reviews.md#inputs) are the same as for the original review replay.
