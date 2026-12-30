<div align="center">

<h1><img src="figures/kernellab.svg" width="34" height="34" align="absmiddle" alt=""/> KernelLab</h1>

**Local inference optimization for Apple silicon and NVIDIA GPUs**

[Quickstart](#quickstart) · [Colab](examples/inference/colab.ipynb) · [Design](docs/inference/architecture.md) · [Results](docs/inference/benchmarks.md) · [Guide](docs/inference/guide.md)

</div>

Give KernelLab a model directory, a GPU and a sample of your requests. It profiles generation, builds and tests GPU kernels, then serves the fastest configuration that passes your checks. It retunes when the model, hardware or workload changes.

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

Choose your GPU below. `kernellab-start` tunes the model, saves the selected configuration under `.kernellab/` and opens a local dashboard where you can send prompts.

**Apple silicon** · MLX, four-bit weights, four prompts per call

```sh
python -m pip install -e '.[metal]'
kernellab-start --model assets/Qwen2.5-0.5B-Instruct \
  --gpu metal --precision q4 --workload examples/inference/questions.jsonl
```

**NVIDIA** · PyTorch, FP16 weights, one prompt per call

```sh
python -m pip install -e '.[cuda]'
kernellab-start --model assets/Qwen2.5-0.5B-Instruct \
  --gpu cuda:0 --precision fp16 --workload examples/inference/checked.jsonl \
  --min-quality 0.75 --include-compile
```

Keep the terminal open while you generate. Stop with Ctrl-C and run `kernellab-start` to reopen the saved deployment. Add `--batch-window-ms 5` to group compatible arrivals or `--shadow` to compare live answers with the reference.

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

Use one JSON object per line. An array of prompts represents simultaneous requests. Separate tuning and verification calls let you see whether the improvement holds up on new inputs. An optional `audit` split checks the selected configuration once more before activation.

```jsonl
{"split":"tune","prompt":"Why is ice less dense than water?","max_tokens":48}
{"split":"verify","prompt":"How does a thermometer work?","max_tokens":48}
{"split":"audit","prompt":"Which planet has the Great Red Spot?","max_tokens":24,"check":{"contains":"Jupiter"}}
```

This is a format example. Use [representative requests](docs/inference/guide.md#workloads) for tuning. Set `--max-p95-ms` for complete calls, `--max-first-token-ms` for the first generated ID and `--max-peak-mib` for measured allocator memory.

## Measurements

<!-- measured:start -->

The same Qwen2.5-0.5B checkpoint ran with Q4 weights on the M1 Pro and FP16 weights on the T4. Each row compares warm calls at one precision on one device. The 12 calls per device were held out from tuning.

| Device and call | Serial mean | Selected mean | Time saved | Saved by generated kernels¹ |
|---|---:|---:|---:|---:|
| [M1 Pro](results/inference/metal/) · 4 prompts | 2,165.4 ms | 1,087.8 ms | 49.8% | 19.9% |
| [T4](results/inference/cuda/) · 1 prompt | 1,214.1 ms | 341.5 ms | 71.9% | 13.0% |

¹ This column compares the selected plan against the same engine with generated kernels disabled. The two savings columns have different baselines.

All 2,304 generated IDs on the Mac and 551 on the T4 matched independent framework loads. The Mac’s p95 time to the first token rose from **111.1 ms to 276.6 ms**. The T4 comparison against Inductor failed the strict score check.

The separate `torch.compile(backend='cudagraphs')` control passed. The selected T4 plan used 63.5% less time than that backend. On both devices, the reference and optimized versions missed the 75% accuracy floor on a four-class support task, so those requests are excluded from the speed comparisons.

<!-- measured:end -->

On a different [single-request Mac workload](docs/inference/benchmarks.md#single-requests-on-the-m1-pro), the selected configuration used 8.8% less time. First-token p95 fell from 50.5 to 34.5 ms.

On Apple silicon the [local server](docs/inference/guide.md#automatic-routing-on-apple-silicon) can choose a plan based on request size. On a [mixed HTTP replay](docs/inference/benchmarks.md#mixed-http-requests-on-the-m1-pro) with 96 new questions, automatic routing used **17.0% less time** than the fixed single-request plan and **20.0% less time** than the fixed batch-four plan. Both plans stayed loaded.

See [method, controls and failures](docs/inference/benchmarks.md) for the time spent tuning, first-token latency, quality checks and reproduction commands.

## Scope

KernelLab runs greedy, single-turn generation on one local GPU. The tested models are Qwen2.5-0.5B-Instruct and SmolLM2-135M-Instruct. The search specializes a bounded set of operators. Model coverage, request shapes and supported precision depend on the backend. Retuning can pause serving.

Matching the reference establishes equivalence on the requests that ran. A reference can give wrong answers. Use task labels, a disjoint [replay](docs/inference/guide.md#independent-checks) and shadow checks before relying on a new workload.

For the earlier checkpoint and prompt evaluation tools, see [KernelLab Eval](docs/evaluation.md). Its `kernellab-eval` command and Python API remain available.
