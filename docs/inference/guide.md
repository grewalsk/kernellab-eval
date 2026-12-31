[KernelLab](../../README.md) / Inference / Using a local model

# From a checkpoint to a running model

The same command profiles a workload, compares several inference plans and activates one local release. The model files stay in place. One state directory represents one deployment.

[Installation](#installation) · [Guided launcher](#guided-launcher) · [Workloads](#workloads) · [Selection](#selection) · [Generation](#generation) · [HTTP](#local-server) · [Updates](#updates-and-rollback) · [Independent checks](#independent-checks) · [Compare deployments](#compare-two-deployments)

## Installation

Python 3.11 or newer on macOS with Apple silicon or Linux with an NVIDIA GPU. Use one accelerator per process. The examples use Python 3.12 on macOS and Python 3.13 on Colab.

```sh
git clone https://github.com/grewalsk/kernellab-eval.git
cd kernellab-eval
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

Install one backend. With a working CUDA build of PyTorch already installed in your environment, pip can reuse it. Check `torch.cuda.is_available()` in that environment before tuning.

| Host | Install | Example options |
|---|---|---|
| Apple silicon | `python -m pip install -e '.[metal]'` | `--gpu metal --precision q4` |
| NVIDIA Linux | `python -m pip install -e '.[cuda]'` | `--gpu cuda:0 --precision fp16` |

The distributed package is called `kernellab-eval`. It provides `kernellab-start` for the dashboard, `kernellab` for inference and [`kernellab-eval`](../evaluation.md) for the original evaluation tools. You can also run `python -m kernellab` from the checkout.

### Guided launcher

After installing a backend, run this from the repository root.

```sh
python -m examples.inference.interactive
```

The [launcher](../../examples/inference/interactive.py) detects the GPU. Add `--gpu cuda:1` to use a specific NVIDIA device. A local copy of Qwen in `assets/Qwen2.5-0.5B-Instruct` is offered as a default. The launcher reads existing files and never downloads a model.

1. Paste the path to a trusted model folder, or drag it into the terminal. Keep a model symlink in the path if you want to switch checkpoints while serving.
2. Choose a representative JSONL workload. The default contains four calls with four questions each. A [paired directory](#automatic-routing-on-apple-silicon) is also supported on Apple silicon.
3. Choose the precision. On Apple silicon the Qwen example defaults to Q4. Other folders default to the checkpoint format. On NVIDIA the default is FP16.
4. On Apple silicon, use `file` to preserve the calls as recorded. For [independent requests](#selecting-for-a-client-load), enter a client count. For [changing traffic](#changing-client-load), enter a range such as `1-8`. The choice applies to this search and the saved deployment.
5. For fully labeled data, set the minimum percentage correct per split. The two bundled question files suggest 75%. Other files default to 100%. With partial labels, every supplied rule must pass. With no labels, the launcher reports that only model agreement can be checked.

Press Return to use a displayed default. The command prints the state directory and opens the dashboard after validation. Add `--shadow` to check each optimized response against stock, or `--no-open` to print the URL without opening a browser. Press Ctrl-C to stop.

Run the launcher with the same paths and mode to reuse the release. Changing the contents at those paths, precision, device, quality floor or target client count triggers a new search. Different paths or modes have separate directories under `local/launches/`. Use `--root PATH` to put them elsewhere. The full `kernellab-start` command also accepts custom timing and memory constraints.

### Models and precision

Point `--model` to a trusted local Hugging Face directory with `config.json`, `model*.safetensors` and tokenizer files with a single-user chat template. The initial backends target full causal attention models with a Qwen2 or Llama decoder. The tested checkpoints are [Qwen2.5-0.5B-Instruct](../../examples/inference/qwen.json) and [SmolLM2-135M-Instruct](../../examples/inference/smol.json). Other head layouts, RoPE variants, dtypes or quantization formats may fail validation. The loader declines checkpoints that require custom model code. There is no CPU serving fallback.

The included downloader uses `curl` and checks SHA-256 against pinned revisions. It never overwrites a file with differing content. Skip downloads when using your own model.

```sh
python examples/inference/fetch.py qwen
python examples/inference/fetch.py qwen --verify-only
# Optional second model
python examples/inference/fetch.py smol
```

- `--gpu auto` selects Metal on macOS and the current CUDA device on Linux. An explicit CUDA index pins the device. A matching hardware name is also accepted. An unavailable pinned device blocks loading.
- `--precision checkpoint` uses the checkpoint representation. An NVIDIA T4 needs `--precision fp16` for the BF16 example.
- `--precision q4` uses affine four-bit weights with groups of 64 and BF16 scales on Metal. The example is quantized at load time in memory.
- Every timing and equality comparison uses the **same precision on both sides**. Selecting Q4 or FP16 is a separate modeling decision. Check your quality criteria at that precision.

## Workloads

For plain text or spreadsheet columns, open [workload.html](../../examples/inference/workload.html) in a browser from your checkout. Paste a prompt per line or use a UTF-8 text file. For labeled data, paste two tab-separated columns without a header and choose an exact answer or a phrase to look for. Select the number of prompts in each call and the output limit. The tool runs in the browser without sending data to a server.

The builder preserves input order, ignores blank lines and keeps whole calls together. A final audit reserves the last fifth of calls rounded down, with a minimum of one call. Tuning gets half of the remaining calls rounded up, and verification gets the rest. Reorder your data if the first or last rows are unrepresentative. Save the file locally and pass its path as `--workload`. For multiline prompts, mixed output limits or explicit splits, use the JSONL format directly.

One UTF-8 JSON object per line. A call contains a single `prompt` or an ordered `prompts` array. Prompts in one array arrive together and share one output limit. A trace of independent single requests should use separate lines. A four-item array measures a four-request burst.

```jsonl
{"split":"tune","prompts":["Define a database index.","Explain a primary key."],"max_tokens":48}
{"split":"verify","prompts":["Why use a queue?","What does a cache store?"],"max_tokens":48}
{"split":"audit","prompts":["What is a transaction?","What is an HTTP request?"],"max_tokens":48}
```

Use many calls from the intended traffic distribution. Preserve real sizes, shared prefixes, token caps, prompt types and burst sizes. The input format models simultaneous arrivals within a call. It does not simulate a continuous arrival process.

| Field | Contract |
|---|---|
| `prompt`, `prompts` | One nonblank string or 1–32 strings. Up to 1,000,000 characters total. |
| `max_tokens` | 1–4,096 output IDs. Defaults to 32. The rendered prompt and maximum output must fit the model context. |
| `split` | Set on every line or omit everywhere. `tune` and `verify` are required when named. `audit` is optional. |
| `check`, `checks` | One rule or an array aligned to the prompts. An entry may be `null` when unlabeled. |
| `id` | Optional input metadata. Result records refer to one-based source lines. |

When splits are omitted, KernelLab uses the first two thirds for tuning, rounded down with at least one line, and the rest for verification. At least two lines are required. Identical whitespace-trimmed prompts cannot cross splits. Deduplicate paraphrases and related sessions yourself when independence matters.

### Quality checks

```jsonl
{"prompt":"Reply with the capital of Italy, one word.","max_tokens":12,"check":{"exact":"Rome"}}
{"prompt":"What continent contains Japan?","max_tokens":24,"check":{"contains":"Asia"}}
{"prompt":"Return the city and country as a JSON object.","check":{"json_keys":["city","country"]}}
```

`exact` trims surrounding whitespace, `contains` ignores case and `json_keys` requires a valid JSON object with at least the named top-level keys. Substring and key tests are limited checks. A false statement containing the desired word can still pass.

The reference must pass every supplied check by default. `--min-quality 0.90` requires labels on **every** prompt and at least 90% passing within **each** split. The model can have wrong answers even when an optimized plan exactly reproduces it. The optimizer never trades away another label or token for speed. Without labels it reports equivalence only.

See the included [simple requests](../../examples/inference/single.jsonl), [four-way bursts](../../examples/inference/questions.jsonl) and [24 labeled calls](../../examples/inference/checked.jsonl). The last file intentionally reuses questions from the other examples for a functional test. Avoid using those overlapping prompts as an independent check.

## Selection

```sh
kernellab optimize --model assets/Qwen2.5-0.5B-Instruct \
  --gpu metal --precision q4 --workload examples/inference/questions.jsonl \
  --state .kernellab
kernellab status
kernellab report --output inference.html
```

This writes to the private directory `.kernellab` in the current directory. Set `--state PATH` on **each** command to use another deployment. Export paths must be new. The report is a self-contained HTML file.

| Option | Default | Effect |
|---|---|---|
| `--rounds` | 2 | Verification passes, 1–20. Use even counts for counterbalanced pairs. |
| `--seed` | 41 | Reproducible pairing and kernel test order. |
| `--max-batch` | 8 | Largest internal group considered, up to 32. Larger input arrays are split in order. |
| `--min-gain` | 0.03 | Require at least 3% lower total time than paired serial stock on verification. |
| `--max-p95-ratio` | 1.05 | Allow up to 5% higher p95 completion time than serial stock. Use `1` to allow no increase. |
| `--max-p95-ms` | unset | Absolute p95 limit per complete call. |
| `--max-first-token-ms` | unset | Absolute p95 limit to the first generated token of each call. Enables a token callback for Transformers. A missing measurement fails this limit. |
| `--max-peak-mib` | unset | Cap observed allocator peak during replay. Includes resident tensors. The allocator can exceed this limit while testing an ineligible plan. |
| `--min-quality` | unset | Require a minimum passing fraction for full labels, independently per split. |
| `--equivalence scores` | enabled | Check every generated ID, finish reason, text, prompt token count and full vocabulary score replay. `tokens` explicitly skips score replay. |
| `--include-compile` | off | Add the Transformers static-cache `torch.compile` decoder to the CUDA search. Allow time for compilation. |
| `--verify-all` | off | Compare every surviving screening plan on the verification calls. The default shortlist includes the top three and the best surviving native and generated-kernel paths. |
| `--force` | off | Retune unchanged inputs. |

The fastest eligible verification plan by total elapsed time is rebuilt and checked on all selection prompts. A failed rebuild moves to the next eligible plan. When no faster plan qualifies, serial stock can activate if it also passes the absolute limits and checks. If you supply an `audit` split, **only the fixed winner** sees it. An audit failure blocks activation without reranking.

GPU kernel selection is bounded by the supported operator families. Read the [implementation notes](architecture.md) for the details and measurement boundaries.

### Reading memory measurements

On Metal, `peak_bytes` measures the peak in active MLX allocations. The server also reports `active_bytes`, `cache_bytes` and `cache_limit_bytes` for the generation path. Cached bytes count unused buffers held for reuse. KernelLab limits this cache to 96 MiB, or less if the host has a stricter setting. The measured active peak and cache limit are separate. Neither bounds the entire process. For example, the first load may temporarily hold higher-precision weights during quantization.

To check a trace with varied input lengths, use the [memory replay](../../scripts/allocator_replay.py) in a checkout. It compares all calls to a live reference and checks retained memory on each return. The second pass reverses the arrival order. No timing claim is made from this check. Apply `kernellab check` separately to enforce the intended quality floor.

```sh
python -m scripts.allocator_replay --state .kernellab \
  --workload local/held-out.jsonl --passes 2 --output memory.json
```

To measure the whole process on macOS, the [footprint monitor](../../scripts/sample_footprint.py) runs that same check in a child process. It samples `ri_phys_footprint` through `proc_pid_rusage` about every 18 ms, records the maximum across polls and retains a time series at roughly quarter-second intervals. The optional stop threshold is in MiB. Peaks between samples can be missed. The monitor can stop a replay after an overrun and cannot prevent an allocation.

```sh
python -m scripts.sample_footprint --workload local/held-out.jsonl --passes 2 \
  --limit-mib 2400 --output memory-monitored.json --samples footprint.json
```

## Generation

```sh
kernellab run --prompt "What makes an index useful?" --max-tokens 48
kernellab run --prompt "What is prefill?" --prompt "What is decoding?" --json
```

Use the Python runtime or server to keep weights and compiled shapes warm. A single CLI invocation also pays startup costs. A capacity or batch shape that has never appeared can still incur compilation or graph capture.

```python
from kernellab import Runtime, deploy

release = deploy(
    model="assets/Qwen2.5-0.5B-Instruct",
    gpu="metal",
    precision="q4",
    workload="examples/inference/questions.jsonl",
    state=".kernellab",
)
with Runtime(".kernellab", prepare=True) as model:
    result = model.generate(["Describe a comet.", "Describe an asteroid."], max_tokens=48)
    for answer in result.answers:
        print(answer.text)
    print(result.release, result.plan, result.metrics["ns"] / 1e6)
```

The sampling policy is greedy. The token count includes an emitted end-of-sequence ID. The decoded string excludes that terminal ID. Live requests have no answer labels. To evaluate annotated prompts, use `optimize` or `check`.

## Local server

```sh
kernellab serve --state .kernellab --port 8765 --batch-window-ms 5
```

For a free localhost port, run `kernellab-start`. Add `--port 8765` to keep the address stable across restarts. It opens a browser at the prompt field when the model is ready. Use `--no-open` to print the address only. For a new checkpoint, pass the same settings as `kernellab optimize` in a single command.

```sh
kernellab-start --model assets/Qwen2.5-0.5B-Instruct --gpu auto \
  --precision q4 --workload examples/inference/checked.jsonl \
  --state local/chat --min-quality 0.75 --max-first-token-ms 150
```

This example uses Apple silicon. Select `--precision fp16` on the T4. The tuner exits before the server loads its model, releasing temporary memory. A failed search prevents startup. Run `kernellab-start --state local/chat` to reopen that deployment. From a source checkout, `python -m kernellab_start` also works.

For the fixed-port example, open [the local dashboard](http://127.0.0.1:8765/) in the same environment. The dashboard sends requests only to the serving process. Keep it in the foreground and stop with Ctrl-C. There is no external proxy, auth layer, hosted endpoint, persistent background service or telemetry client.

```sh
curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompts":["Define a key.","Define a value."],"max_tokens":32}'
curl -s http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Describe a rainbow."}],"temperature":0,"max_tokens":48}'
```

`/generate` returns ordered answers, IDs, finish reasons, timing counters and the active release. The chat endpoint accepts a single user message, model `local`, `temperature=0`, `n=1` and `stream=false`. `GET /v1/models` lists that alias. Other sampling parameters, tools, chat history and streaming are unsupported. Use the loopback server only with trusted clients on the host.

### Batching independent clients

By default, each HTTP request is dispatched separately. Explicit arrays can still be batched internally. With `--batch-window-ms 5` the process waits up to five milliseconds from arrival for compatible single-prompt requests. `0` joins work already queued without an extra wait. Queue time can increase latency when traffic is light.

The scheduler follows these rules.

- It uses FIFO order and the active plan’s maximum batch size
- It groups only equal token limits and keeps an explicit burst intact
- It disables cross-request batching for plans that reuse prefixes
- It returns each caller only its own answer
- It retries requests separately if a joined inference fails.

When you specify a window, `kernellab-start` reports if the loaded plan has batch size one or reuses prefixes. Both settings keep HTTP requests separate. A multi-prompt call and separate clients can perform very differently. Use the [closed-loop replay](clients.md) to check a deployment.

Queued `/generate` calls include `metrics.requests`, `queued_ns` and `elapsed_ns`. Generation time is shared by the batch. Do not add it across clients as if each used a separate GPU.

### Selecting for a client load

On Apple silicon, use `--clients` when each caller sends a single request, waits for its reply and sends the next one. The example selects a plan for eight concurrent callers. Supply a new state directory to keep that plan separate from other deployments.

```sh
python examples/inference/reviews.py --batch 1 --out local/arrivals
kernellab-start --state local/arrivals/server --clients 8 --batch-window-ms 5 \
  --model assets/Qwen2.5-0.5B-Instruct --gpu metal --precision q4 \
  --workload local/arrivals/selection.jsonl --max-batch 4 --max-peak-mib 1024 \
  --min-quality 0.75 --max-p95-ratio 1 --verify-all
```

Use 1 through 32 clients. Provide at least one prompt per client in each nonempty split. The launcher interprets every prompt as a separate request, including prompts in arrays. It preserves output caps, split boundaries and answer rules. Initial groups follow file order. Queue trials shuffle requests within each split. A batch window defaults to 5 ms in this mode. Set it to zero to use only requests already waiting. The window is an input to the search and remains fixed while serving.

The [client tuner](../../kernellab_traffic.py) first tests representative groups up to the smaller of the client count and `--max-batch`. It can group adjacent prompts with the same token limit. It tests the fastest eligible plan at each batch size again through the [serving queue](../../kernellab/dispatch.py). It excludes plans that share a prompt prefix across requests. All optimized plans must pass exact answer and score checks. The queue tests include time waiting for a batch and time on the GPU. HTTP and JSON are measured separately in the [live comparison](queued.md).

Choose `--max-p95-ms` to limit both grouped completion p95 and the queue’s per-request p95. `--max-first-token-ms` includes time in the queue during the client comparison. The API sends the complete response at once. Among plans that meet these constraints, KernelLab selects the one that finishes the same requests in the least time. It rechecks the observed dispatch groups. An optional final audit repeats both the grouped and queue checks without reranking.

Stop with Ctrl-C and reopen with `kernellab-start --state local/arrivals/server`. It keeps the client count and window and repeats client selection on input changes. Repeat the complete command to change the target load or window. This option calibrates one fixed plan. It leaves the number of actual connections unrestricted by that choice. The changing-load option below pairs two client searches.

The inner `traffic/` directory contains a standard release for inspection with `kernellab status` or `kernellab check`. Use the parent directory and `kernellab-start` for serving or refreshing this deployment. The ordinary optimizer and `ensure` do not perform client selection. Keep a separate state directory for [paired profiles](#automatic-routing-on-apple-silicon).

### Changing client load

Use this option when the same service alternates between isolated requests and several independent callers. Start with a representative JSONL file and a new state directory. The launcher runs the client search once for one caller and again for the requested number. It uses the same file, precision, quality, memory and latency requirements for both. On Apple silicon, this example targets one and eight callers.

```sh
python examples/inference/reviews.py --batch 1 --out local/reviews-in
kernellab-start --varying-clients 8 --state local/variable \
  --model assets/Qwen2.5-0.5B-Instruct --gpu metal --precision q4 \
  --workload local/reviews-in/selection.jsonl --max-batch 4 \
  --batch-window-ms 5 --min-quality 0.75 --max-p95-ratio 1 \
  --max-peak-mib 1024 --verify-all
```

The [router](../../kernellab_varying.py) uses the requests waiting in the queue. It never needs the caller to identify the load. A request that finds no other request waiting starts immediately. When the busy plan batches prompts and other compatible requests are already queued, the server can wait for a full group up to the configured window, measured from the oldest arrival. A partial group at expiry sends only the oldest request. The others keep their positions. Incompatible token limits, explicit arrays and dashboard requests form boundaries. For a batch width above one, an explicit array with at least that many prompts uses the batch plan.

- The two validated client configurations live in `single/traffic` and `burst/traffic`. The one-client search can retain the framework reference. The server loads the model once and checks both plans again with both layouts in memory. It enforces the allocator limit during generation.
- If both searches select a batch size of one, the server still starts. It uses the single-request plan when the queue is empty and the busy plan when another caller is waiting or an array contains several prompts. Neither path groups requests. `/generate` identifies the release that answered and sets `metrics.client_route` to `single` or `burst`. Both routes can select the same implementation.
- `/health` reports both release IDs and the batch size. `--shadow` compares live replies with serial inference and quarantines both routes on a mismatch. The dashboard displays each plan’s own selection data. The [changing-load HTTP test](varying.md) measures switch behavior separately.
- Reopen with `kernellab-start --state local/variable`. Changing the source workload, model or device triggers both searches before serving resumes. To change the high client count or window, repeat the original command with the new value. Failed pairing blocks service. To open an individual configuration use `--state local/variable/single` or `--state local/variable/burst`.

These are two independent searches under fixed loads. Selection cannot guarantee a speedup for every mixture, arrival rate or partial group size. One extra search and keeping both layouts resident have real costs.

### Automatic routing on Apple silicon

For a mix of single requests and bursts, keep two validated plans for the same model. The server loads the model once. After grouping compatible arrivals, it runs full groups on the burst plan and smaller groups on the single-request plan. Larger arrays use the burst plan in chunks. A partial group on the single-request plan runs in caller order. The threshold is fixed at the burst plan’s batch size.

**Start from a workload directory.** Put individual calls in `single.jsonl` and one consistent group size in `burst.jsonl`. Each file needs its own tuning and verification calls. Add an audit split for a final check. Keep the same prompt in the same split if it occurs in both files. Use a separate state directory for the pair.

```sh
mkdir -p local/traffic
cp -n examples/inference/single.jsonl local/traffic/single.jsonl
cp -n examples/inference/questions.jsonl local/traffic/burst.jsonl
kernellab-start --model assets/Qwen2.5-0.5B-Instruct --gpu metal --precision q4 \
  --workload local/traffic --state local/plans --verify-all --max-peak-mib 1024 \
  --batch-window-ms 5 --shadow
```

The example uses six single calls and four arrays of four questions. These are small functional tests. Use your own traffic for measurements. The launcher validates both files before starting either search. It passes the same tuning limits to two processes in sequence. With an explicit `--min-quality`, label every prompt in both files. The example uses the default rule that all provided checks must pass.

The two state directories are `local/plans/single` and `local/plans/burst`. Each has its own activation and rollback history. Serving starts only if both searches and the shared startup checks pass. One search can succeed while the other fails. In that case inspect each deployment separately with `kernellab status --state PATH`. No paired endpoint opens. If a width keeps the reference or chooses an incompatible configuration, the valid plan can still serve by itself.

Reopen the pair and choose server options without repeating the model paths. Changes to either input file will trigger the corresponding search. A change to the shared model or GPU can require both searches.

```sh
kernellab-start --state local/plans --batch-window-ms 5
```

**Use existing deployments.** For different tuning policies on each route, run the [two Apple searches](benchmarks.md#reproduce) separately. Check that one selected plan has batch size one and the other has a larger size.

```sh
kernellab status --state .kernellab
kernellab status --state local/interactive
kernellab-start --state .kernellab --single-state local/interactive --batch-window-ms 5
```

The dashboard selector changes the report you inspect. Request size determines the plan that runs. `/generate` includes its `release` and `metrics.route_width`, and `/health` lists both releases. Add `--shadow` to check every answer against serial generation. A mismatch quarantines both routes in the current process.

Both plans must use the compiled Metal engine, fresh caches, score validation and identical model, precision, device and runtime. Budget memory for both packed layouts. The server tests both with the smaller configured peak limit before serving and checks measured allocator usage on each call. It checks both state directories for changes. If a new pair fails validation or becomes incompatible, generation stops until the inputs are corrected. Either valid deployment can still run by itself with `kernellab-start --state PATH`.

Use a [mixed HTTP replay](benchmarks.md#replay-a-mix-of-requests-over-http) to check the choice on your traffic. The example uses a five-millisecond window. Adjust it to your latency budget. No delay is added for an explicit array of multiple prompts.

### Shadow checks

Use `kernellab serve --shadow` or `Runtime(..., shadow=True)` for an additional serial answer on each optimized request. A difference in text, IDs, finish reason or prompt length returns the serial answer and quarantines the plan in that process. The health response exposes this change. The normal route resumes after another release loads or the process is recreated. Shadow mode does extra inference work, does not replay vocabulary scores live and does not change the saved release.

## Updates and rollback

```sh
kernellab ensure
kernellab ensure --force
kernellab rollback
kernellab status --json
```

`ensure` checks file contents, device information, settings, package versions and runtime source. If the fingerprint changed, it profiles and optimizes again. `Runtime` checks for input, pointer and device changes before inference. The server also checks during idle time, every five seconds by default. Use `--poll` to change that interval.

Replace a complete model directory by swapping a symlink or publish the workload by atomic rename. A partial update can block serving. Retuning is synchronous, so allow for downtime. An unsupported checkpoint, unavailable GPU or failed validation leaves the prior pointer intact. A stale release cannot serve changed inputs. Restore the inputs or run `ensure` again after correcting them. Restart after a runtime upgrade.

Rollback verifies the previous release, the current input fingerprint and a canary on the actual model. When the old weights have changed in place, restore the previous checkpoint or switch the symlink back first.

The state store contains absolute input paths, model and workload digests, generated kernel files, timing records, software versions and check outcomes. It does not copy weights or record prompt or completion text. Keep it private. An exported report omits paths and prompts but includes the model folder name, shape statistics and device details.

### Moving a deployment to a new machine

Bring a trusted copy of a **single** deployment directory and the model and workload files. If saved paths no longer exist, point to the new local copies. Install the target backend first.

```sh
kernellab-start --retarget --state local/copied-release --gpu auto \
  --model assets/Qwen2.5-0.5B-Instruct --workload examples/inference/checked.jsonl
```

This command inherits precision, search settings and validation thresholds from the active release. `--gpu` defaults to `auto`. If a path is omitted it uses the recorded path. On Apple silicon it reports and skips the CUDA-only `torch.compile` candidate. A Metal Q4 release needs a separate search with supported precision on NVIDIA. To change any other policy, use the ordinary search command.

KernelLab recomputes the fingerprints and selects a new plan when the hardware, software, files or settings changed. A repeat invocation reuses an unchanged release. Retargeting runs a new reference on the destination. Compare quality separately on each backend because the same checkpoint can produce different answers on different devices.

## Independent checks

The replay compares a fixed deployment against a named control. If every request has a label and at least one answer passes, the summary and HTML report include **time per passing answer**. The numerator is the total warm time for all calls, including wrong answers. The denominator counts passing prompts across all timed repetitions. A four-prompt call contributes one elapsed time and up to four passes. This measures how much warm execution time it took to obtain a passing answer on average. It excludes startup, tuning and idle capacity. Accuracy counts distinct prompts once. Choose labels that reflect the task.

```sh
python examples/inference/public_workload.py --batch 4 --out local/public
kernellab check --workload local/public/audit.jsonl --against serial --output held-out.json
python -m scripts.verify_generation --workload local/public/audit.jsonl --output direct.json
python -m scripts.summarize_inference held-out.json
python -m scripts.replay_report --output comparison.html held-out.json direct.json
```

`comparison.html` shows the held-out timing, individual pairs, correctness counts and the approximate number of calls needed to offset tuning. To add repeat runs or controls, pass their JSON files on the same command line. The export accepts a successful score-checked serial comparison plus optional `check`, `verify_generation` and `http_replay` results from the same release and the same fresh trace. Use different seeds for repeats of a control and even round counts. This step runs offline without loading the model. Use trusted records and inspect any exported file before sharing it.

Use `--batch 1` for a single-request deployment. `check` never retunes or promotes. It rejects overlap with the active selection or final audit prompts. It compares against `serial`, `batch`, `no-kernels`, `no-packing` or `compile`, where supported by the release. A fresh check has its own optional `--min-quality`. Explicit `--scores` strengthens an earlier token-only release. A successful comparison can still be slower. Inspect `relative_time` and p95.

Exit code `0` means the check passed, `2` indicates a failed comparison, and `1` indicates a runtime or input failure. An invalid CLI option can also return `2` from the command-line parser. Compare timings only when the JSON records the required equivalence. The [benchmark protocol](benchmarks.md) explains the included runs, including where a control changed answers.

### Measure passing answers under a deadline

Use an independent, **fully labeled** trace. Time each complete call, including text assembly and device synchronization. The example assumes an existing deployment and a new workload at `local/labeled.jsonl`.

```sh
trace=local/labeled.jsonl
python -m scripts.verify_generation --workload "$trace" --output local/direct.json
kernellab check --workload "$trace" --against serial --min-quality 0.75 \
  --rounds 2 --seed 73 --output local/serial-73.json
python -m scripts.deadline --workload "$trace" --independent local/direct.json \
  --deadline-ms 500 local/serial-73.json
python -m scripts.replay_report --workload "$trace" --output local/answers.html \
  local/serial-73.json local/direct.json
```

The [calculator](../../scripts/deadline.py) charges all elapsed time. It counts a prompt only if its answer passes and the **whole group** finishes by the deadline, inclusive. For example, a four-request call finishing in 480 ms with one incorrect reply contributes 480 ms and three passing answers at a 500 ms deadline. A 510 ms call contributes 510 ms and zero passes. If nothing qualifies, the JSON reports `null` for the time per pass.

Use the HTML input to try other limits. For more repetitions, add matching serial records from processes with distinct seeds. The calculator verifies the input digest, labels, timing pairs, score coverage and independent generation totals. The report includes timing and pass counts without the input or output text.

This measures warm calls on the host. Queueing, network time, GPU sharing, startup and tuning are outside the measurements. The example deadline is illustrative and does not affect plan selection. Set `--max-p95-ms` during optimization for an actual p95 requirement.

### Check accuracy by label

An overall threshold can hide mistakes concentrated in one class. For classification tasks, provide an `exact` check on every prompt in the replay. The optional `--by-label` switch prints each expected class and its correct count. It also works with `scripts.replay_report --workload`. Leave it off if expected answers are sensitive.

```sh
python -m scripts.deadline --workload "$trace" --independent local/direct.json \
  --deadline-ms 500 --by-label --min-per-label 0.75 local/serial-73.json
```

`--min-per-label` runs an additional check after timing. It exits with status 2 if accuracy on any expected label falls below the requested floor. It uses distinct prompts, including late answers. This check does not change the active release or the overall `--min-quality` selection rule. Omit `--by-label` to receive the minimum measured accuracy and the pass decision without revealing class names. The [Yelp review workload](reviews.md) demonstrates an overall pass with one weak class.

The [client replay](clients.md) measures a separate quantity. It times single requests over HTTP, including queueing and reading the response, while varying how many clients are active.

### Compare two deployments

A useful control is the configuration you already serve. Keep two state directories and both original selection files. Use the same model files, software, device and precision for both. Each plan must have passed score validation, and the new trace must exclude **both** deployments’ selection prompts.

```sh
python -m scripts.compare_releases --state local/new --control-state local/previous \
  --workload local/new-requests.jsonl --output fresh-pair.json
python -m scripts.summarize_inference fresh-pair.json
```

The [comparison](../../scripts/compare_releases.py) checks both plans against serial answers and rebuilds each for a full score replay. It uses the candidate’s absolute latency and memory limits. Supply `--min-quality` for a labeled trace. The default requires every supplied answer check to pass. A positive `time_reduction_pct` means the candidate took less time. In the raw pairs, `stock` refers to the other deployment and `candidate` to `--state`. The ordinary framework model supplies the reference answers.

The script never switches the active plan. Check first-token latency and full-call p95 as well as average time. When the other release exceeds a candidate limit, the record lists `control_budget_violations`. For a single HTML report with both comparisons, include a successful serial replay on the same trace. The report keeps the baselines in separate rows.

```sh
kernellab check --state local/new --workload local/new-requests.jsonl \
  --against serial --output stock.json
python -m scripts.replay_report --state local/new --control-state local/previous \
  --output previous-vs-new.html stock.json fresh-pair.json
```
