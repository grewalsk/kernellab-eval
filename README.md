<div align="center">

<h1><img src="figures/kernellab.svg" width="34" height="34" align="absmiddle" alt=""/> KernelLab</h1>

**Local inference optimization for Apple silicon and NVIDIA GPUs**

[Quickstart](#quickstart) · [Colab](examples/inference/colab.ipynb) · [Design](docs/inference/architecture.md) · [Results](docs/inference/benchmarks.md) · [Guide](docs/inference/guide.md)

</div>

Give KernelLab a model directory, a GPU and a sample of your requests. It profiles generation, builds and tests GPU kernels, then serves the fastest configuration it validates. It retunes when the model, hardware or workload changes.

<picture>
  <source media="(max-width: 640px)" srcset="figures/inference-mobile.png"/>
  <img src="figures/inference.png" width="100%" alt="KernelLab replay for a Qwen model on an Apple M1 Pro. The report compares time per call and shows how many token IDs and vocabulary scores matched."/>
</picture>

Open [the offline explorer](docs/inference/explorer.html) from your checkout to inspect each run, including rejected configurations. The [raw timings and generated kernels](results/inference/) are in the repository.

## Quickstart

Use Python 3.11 or newer. The example downloads a pinned copy of Qwen2.5-0.5B-Instruct. You can also point `--model` at a [supported local checkpoint](docs/inference/guide.md#models-and-precision).

```sh
gh repo clone grewalsk/kernellab-eval
cd kernellab-eval
python3 -m venv .venv
source .venv/bin/activate
python examples/inference/fetch.py qwen
```

Choose your GPU below. `kernellab-start` tunes the model, saves the selected configuration under `.kernellab/` and opens a local dashboard where you can send prompts. These examples require 75% of the keyword checks to pass in each split and exact agreement with the reference model.

**Apple silicon** · MLX, four-bit weights, four prompts per call

```sh
python -m pip install -e '.[metal]'
kernellab-start --model assets/Qwen2.5-0.5B-Instruct \
  --gpu metal --precision q4 --workload examples/inference/questions.jsonl \
  --min-quality 0.75
```

**NVIDIA** · PyTorch, FP16 weights, one prompt per call

```sh
python -m pip install -e '.[cuda]'
kernellab-start --model assets/Qwen2.5-0.5B-Instruct \
  --gpu cuda:0 --precision fp16 --workload examples/inference/checked.jsonl \
  --min-quality 0.75 --include-compile
```

Keep the terminal open while you generate. Stop with Ctrl-C and run `kernellab-start` to reopen the saved deployment. Add `--batch-window-ms 5` to group compatible arrivals or `--shadow` to compare live answers with the reference.

To enter your own paths interactively, run `python -m examples.inference.interactive` from the checkout after installing a backend. The [guided launcher](docs/inference/guide.md#guided-launcher) saves each setup separately under `local/launches/`.

On Apple silicon, choose how requests arrive.

- [`--clients 8`](docs/inference/guide.md#selecting-for-a-client-load) selects a plan using eight independent callers and the serving queue.
- [`--varying-clients 8`](docs/inference/guide.md#changing-client-load) tunes at one and eight callers and switches plans as the queue fills.
- A [workload folder](docs/inference/guide.md#automatic-routing-on-apple-silicon) with `single.jsonl` and `burst.jsonl` tunes two plans and routes calls by group size.

For a headless workflow, use `kernellab optimize` with the same tuning options. Then run any of these commands.

```sh
kernellab run --prompt "Why do stars twinkle?" --max-tokens 48
kernellab report --output inference.html
kernellab serve --port 8765
```

The [local API](docs/inference/guide.md#local-server) keeps the model warm and serves the dashboard at [127.0.0.1:8765](http://127.0.0.1:8765/).

## From input to deployment

| Step | What happens |
|---|---|
| [Profile](docs/inference/architecture.md) | Measure tokenization, prompt processing, decoding and text assembly using the supplied requests. |
| [Generate kernels](docs/inference/architecture.md#apple-silicon) | Specialize Metal or Triton programs to the model’s tensor shapes. Test their numerical output and time them on the device. |
| [Tune generation](docs/inference/guide.md#selection) | Try batch sizes, cache layouts, attention implementations, weight packing and decoding strategies supported by the backend. |
| [Check outputs](docs/inference/architecture.md#correctness-boundary) | Compare tokens, text, stop reasons, prompt lengths and every vocabulary score. Test supplied answer rules and enforce latency and memory limits. |
| [Activate](docs/inference/architecture.md#saved-deployment-and-lifecycle) | Rebuild the winner, run the final audit and switch releases atomically. Keep the reference if it passes and no improvement qualifies. |
| [Retune](docs/inference/guide.md#updates-and-rollback) | The running server detects changes to the checkpoint, workload or device. `kernellab ensure` also checks for changes on demand. |

### Bring your own workload

Open [the offline workload builder](examples/inference/workload.html) from your checkout to paste prompts or two spreadsheet columns with prompts and expected answers. It exports a JSONL file you can pass to `--workload`.

Use one JSON object per line. An array of prompts represents simultaneous requests. Separate tuning and verification calls let you see whether the improvement holds up on new inputs. An optional `audit` split checks the selected configuration once more before activation.

```jsonl
{"split":"tune","prompt":"Why is ice less dense than water?","max_tokens":48}
{"split":"verify","prompt":"How does a thermometer work?","max_tokens":48}
{"split":"audit","prompt":"Which planet has the Great Red Spot?","max_tokens":24,"check":{"contains":"Jupiter"}}
```

This is a format example. Use [representative requests](docs/inference/guide.md#workloads) for tuning. Set `--max-p95-ms` for complete calls, `--max-first-token-ms` for the first generated ID and `--max-peak-mib` for measured allocator memory.

## Measurements

<!-- measured:start -->

These are warm generation times for Qwen2.5-0.5B-Instruct. Each row uses 12 distinct calls held out from tuning and 72 timed pairs. The Mac uses Q4 and the T4 uses FP16. Workloads differ across rows.

| Device and call | Serial mean | Selected mean | Time saved | Kernel contribution¹ |
|---|---:|---:|---:|---:|
| [M1 Pro](results/inference/metal-cache-single/) · 1 prompt | 232.1 ms | 213.8 ms | 7.8% | 6.4% |
| [M1 Pro](results/inference/metal-cache/) · 4 prompts | 939.0 ms | 541.4 ms | 42.3% | 19.2% |
| [T4](results/inference/cuda/) · 1 prompt | 1,214.1 ms | 341.5 ms | 71.9% | 13.0% |

¹ A separate paired run measures time saved against the same engine with generated kernels disabled. The two percentages have different baselines.

Independent framework loads matched all 3,431 generated token IDs across these traces. First-token p95 on the Mac fell from 42.7 to 37.8 ms for single prompts and rose from 42.7 to 128.9 ms for groups of four.

On a [mixed HTTP replay](docs/inference/benchmarks.md#mixed-http-requests-on-the-m1-pro) of 96 questions, automatic routing averaged **286.5 ms** per call. Keeping the single-request plan fixed took 347.4 ms and keeping the batch plan fixed took 361.0 ms. Both layouts stayed loaded.

The T4 plan used 63.5% less time than `torch.compile(backend="cudagraphs")`. Inductor changed vocabulary scores, so its comparison was excluded. Neither device reached the 75% accuracy floor on a separate [support routing task](docs/inference/benchmarks.md#support-routing).

On [128 labeled reviews](docs/inference/reviews.md), both plans classified 103 correctly. With four reviews per call, time per correct label fell from 78.3 to 61.0 ms. The same plan ran [slower with separate HTTP clients](docs/inference/clients.md).

For [eight independent clients](docs/inference/queued.md), the plan selected through the serving queue used **18.6% less wall time** than serial inference on 256 additional reviews. Request p95 went from 612.5 to 448.4 ms. Both classified 127/128 negative and 74/128 positive reviews correctly. With one client, this plan used 19.3% more time. A [separate search for one client](docs/inference/queued.md#changing-the-client-count) kept serial inference.

When [traffic alternated between one and eight clients](docs/inference/varying.md), switching plans took 10.3% less time than fixed single-request serving and 0.4% less than the fixed batch plan. This shared-Mac run missed the 3% requirement against the batch plan.

<!-- measured:end -->

See [method, controls and failures](docs/inference/benchmarks.md) for the time spent tuning, first-token latency, quality checks and reproduction commands.

## Scope

KernelLab runs greedy, single-turn generation on one local GPU. The tested models are Qwen2.5-0.5B-Instruct and SmolLM2-135M-Instruct. The search specializes a bounded set of operators. Model coverage, request shapes and supported precision depend on the backend. Retuning can pause serving.

Matching the reference establishes equivalence on the requests that ran. A reference can give wrong answers. Use task labels, a disjoint [replay](docs/inference/guide.md#independent-checks) and shadow checks before relying on a new workload.

For the earlier checkpoint and prompt evaluation tools, see [KernelLab Eval](docs/evaluation.md). Its `kernellab-eval` command and Python API remain available.
