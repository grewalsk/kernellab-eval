[KernelLab](../../README.md) / Inference / Using a local model

# From a checkpoint to a running model

The same command profiles a workload, compares several inference plans and activates one local release. The model files stay in place. One state directory represents one deployment.

[Installation](#installation) · [Workloads](#workloads) · [Selection](#selection) · [Generation](#generation) · [HTTP](#local-server) · [Updates](#updates-and-rollback) · [Independent checks](#independent-checks) · [Compare deployments](#compare-two-deployments)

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

Queued `/generate` calls include `metrics.requests`, `queued_ns` and `elapsed_ns`. Generation time is shared by the batch. Do not add it across clients as if each used a separate GPU.

### Automatic routing on Apple silicon

For a mix of single requests and bursts, keep two validated plans for the same model. The server loads the model once. After grouping compatible arrivals, it runs full groups on the burst plan and smaller groups on the single-request plan. Larger arrays use the burst plan in chunks. A partial group on the single-request plan runs in caller order. The threshold is fixed at the burst plan’s batch size.

After running the [two Apple searches](benchmarks.md#reproduce), check that one selected plan has batch size one and the other a larger size.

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

## Independent checks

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
