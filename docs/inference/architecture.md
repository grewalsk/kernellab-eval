[KernelLab](../../README.md) / Inference / Implementation

# How a release is built

KernelLab optimizes **the code that generates tokens**. Its output is a local configuration for a particular model, precision, GPU, workload and software stack. The model’s learned parameters stay on disk unchanged.

| Stage | Inputs and decisions | Code |
|---|---|---|
| Identify | Hash weights, configuration, tokenizer files, trace, policy and runtime. Record device and package versions. | [identity.py](../../kernellab/identity.py) |
| Profile | Use actual prompts and output caps. Measure tokenization, prompt processing, token generation and text assembly separately. | [Metal](../../kernellab/metal/runtime.py) · [CUDA](../../kernellab/cuda/runtime.py) |
| Generate | Specialize a small library of GPU programs to the model’s tensor shapes. Compile and compare each operator on device. | [Metal source](../../kernellab/metal/source.py) · [Triton](../../kernellab/cuda/kernels.py) |
| Search | Combine surviving kernels with supported batch widths, cache allocation, attention layouts and decode engines. | [search.py](../../kernellab/search.py) |
| Verify | Pair full calls with stock generation. Check answer rules, tokens and vocabulary values. Rebuild the selected plan. | [benchmark.py](../../kernellab/benchmark.py) |
| Activate | Write a private release, verify its contents, then replace the active pointer atomically. | [registry.py](../../kernellab/registry.py) |
| Serve | Load the plan on the current device, check a canary and handle input changes. | [Runtime](../../kernellab/deployment.py) · [HTTP](../../kernellab/server.py) · [queue](../../kernellab/dispatch.py) |

## Profiling and measurement

The reference is serial greedy generation from the local framework at the **requested precision**. For a burst, stock processes the prompts in order. The search also tries native batching when the workload contains bursts. Raw wall time includes chat-template rendering, tokenization, prefill, decoder execution, stopping, detokenization and synchronization. The caller receives a complete response.

The diagnostic profile uses individual prompts at the short, middle and long input lengths of the tuning split. It synchronizes between stages, so the stages should not be added up to predict service throughput. The search uses actual batch sizes, prompt lengths, prefix overlap, supported operations and operator timings to build a finite set of plans. The score comes from the full request measurements.

Each paired trial warms both runners on the same call before measuring. The static-cache compiler comparison uses the longest required capacity for warmup in the current implementation. Each verification pass shuffles calls, then reverses the order within each pair on the next pass. A new shape can still trigger one-time work inside a timed call. The JSON contains warmup times and individual observations.

The time ratio divides summed candidate wall time by summed control wall time. p95 uses the nearest-rank statistic across calls. With a small sample this can be the single slowest observation. First-token time means the first generated ID available to the host in a call. It is not a streaming service metric. Peak memory comes from the framework’s allocator, covers tensors resident in the process and can include both runners in a pair. It excludes memory held outside that allocator. The runtime separately records loading and end-to-end search time.

## Apple silicon

[MLX-LM](https://github.com/ml-explore/mlx-lm) supplies the stock generator, tokenizer and model. The compiled path uses `mx.compile` for a single decoding step and [MLX custom Metal kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html) for selected operators.

- [Projection generation](../../kernellab/metal/projections.py) can pack query, key and value matrices or the feed-forward gate and up projections. Dense and four-bit paths have different layouts.
- The [four-bit kernel](../../kernellab/metal/kernels/q4.metal) processes affine groups of 64 features. A SIMD group computes four output channels. The multi-row variant reads a weight tile once for several input vectors. Per-row reductions help preserve the single-request accumulation order.
- [Decoding](../../kernellab/metal/decode.py) tests attention masks and cache layouts. Indexed writes place each sequence’s next key and value at its own position. Padded tails never contribute to the selected output.
- [Prefix reuse](../../kernellab/metal/prefill.py) is scoped to a single input call. A shared token prefix may be reused if the plan survives answer and score checks. The [alignment heuristic](../../kernellab/metal/layout.py) applies only to the tested M1 Pro and Qwen Q4 geometry. The candidate must still pass full validation.
- Native chunked prefill, a compiled decoder with native matrix operations and [generated token selection](../../kernellab/metal/kernels/choose.metal) provide alternative execution paths.

The packed layouts consume additional memory. A memory cap may rule out the fastest unbounded plan. Prefix reuse, batching and generated kernels must actually execute in a measured comparison or their plans fail the corresponding checks.

### Reusable memory on Metal

MLX can keep unused buffers for future allocations. A variety of passage lengths can leave substantial [cached memory](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.get_cache_memory.html) after active tensors have been freed. A low peak reading for a call can coexist with a much larger process footprint.

The [allocator guard](../../kernellab/metal/allocator.py) caps this pool at 96 MiB while loading, building, profiling, probing, running and auditing Metal plans. It preserves a stricter host limit and restores the prior setting after the operation, including on exceptions. MLX reclaims excess cache [on its next allocation](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_cache_limit.html). KernelLab checks again on return and clears any excess so it does not sit idle. This cache holds free allocation buffers. It is separate from the keys and values used to generate tokens.

The policy is serialized within the process because the MLX setting is process-wide. Run KernelLab in its own serving process when other applications on the host use MLX. The setting cannot limit live arrays, model size, native libraries, compiler allocations or the footprint of another process. See the [long-passage replay](benchmarks.md#answers-from-supplied-passages).

## NVIDIA

The CUDA backend loads a local Transformers causal language model with PyTorch scaled dot-product attention. Prompt prefill uses the ordinary model. The [decoder](../../kernellab/cuda/decode.py) captures reusable CUDA graphs, updates preallocated keys and values and retains up to two batch/capacity shapes per runner. Buffers are cleared after a request. A shape that has been evicted needs a new capture.

- The attention choices include explicit key/value expansion, grouped query heads sharing keys and, for a single sequence, sliced attention at the exact growing key length between captured graph segments.
- [Weight packing](../../kernellab/cuda/projections.py) combines QKV projections and optionally the gate and up projections. This uses a single linear operation for each group on the decode path. Keeping the unmodified model for prefill and the reference has a measurable memory cost.
- [Triton programs](../../kernellab/cuda/kernels.py) cover rotary embedding fused with cache writes, gated activation and two RMS normalization choices. One keeps the framework’s mean-square reduction and fuses only the remaining scaling operations. [Triton JIT](https://triton-lang.org/main/python-api/generated/triton.jit.html) specializes the launches by shape, block size, warp count and precision. Each trial records the emitted source and, when available, a digest of the compiled PTX.
- `--include-compile` adds a Transformers [static KV cache](https://huggingface.co/docs/transformers/en/kv_cache) with [`torch.compile`](https://docs.pytorch.org/docs/2.14/generated/torch.compile.html) using Inductor, `fullgraph=True`, `dynamic=False` and `mode="reduce-overhead"`. The same control is available in `check`. The optional CUDA Graphs compiler experiment uses a different backend and is identified separately.

Kernel generation specializes packaged templates with bounded parameters. The loader verifies the source digest and reconstructs the allowed specialization. It never executes a Python program supplied in a release record.

## Correctness boundary

1. Stock outputs must have the expected batch cardinality, valid lengths and finish reasons. Label thresholds apply per split.
2. Operator tests include model-derived values and additional numerical cases. A passing operator can still change full-model results.
3. Warmups and timed comparisons check output IDs, text, order, prompt lengths and finish reasons against saved stock answers. Unstable serial controls block a search.
4. Score mode checks a sample during screening and then every generated position of the rebuilt winner. The [Metal audit](../../kernellab/metal/audit.py) uses token-by-token eager teacher forcing with the MLX-LM prefill boundary. It compares raw logits for the compiled engine and log probabilities for the stock engine. The [CUDA audit](../../kernellab/cuda/runtime.py) independently advances the model one verified ID at a time and compares raw logits represented as FP32. Non-finite values and missing frames fail. Digests avoid writing vocabulary vectors to disk.
5. A supplied `audit` split is checked only after selection. A separate [fresh replay](../../kernellab/check.py) cannot change the release. [Independent generation](../../scripts/verify_generation.py) loads the checkpoint separately through the unmodified framework and compares every returned answer field.

The results are empirical and limited to the tested calls. Use fresh inputs, task-specific labels and shadow comparisons where appropriate. A correct replay does not establish task accuracy on unlabeled inputs. Running only token checks can conceal score drift that eventually changes an answer.

## Serving independent clients

A group supplied in one call can share a prompt prefix. Independent callers cannot. The [client search](../../kernellab_traffic.py) first screens complete calls and checks the fastest eligible configuration per fresh-cache batch width through `Dispatch`. Workers put one prompt into the queue and wait for a response before sending the next. The foreground thread owns the model. A failed join disqualifies the trial even when the server could recover by retrying single requests.

Both arms use the same shuffled per-client schedules. Order reverses between passes. The rank uses the sum of elapsed time from first submission to last reply across passes. The p95 calculation counts the latency of each request, including its time in the queue. Before a plan qualifies, a separate runner must reproduce the answers and scores from each distinct ordered group, including warmups. If supplied, the final audit checks a fixed choice. New client activations also bind the tuner source, client count and window to the release. Changing the model or GPU repeats the client search. The default single-plan and paired-profile flows do not use this additional step.

## Saved deployment and lifecycle

```text
.kernellab/
  active.json               current and previous release digests
  writer.lock               one writer at a time
  runs/<id>/
    report.json             profile, operator probes, decisions, raw timing pairs
    release.json            validated plan, inputs, metrics and report digest
    kernels/                generated source files keyed by content
```

The writer checks the inputs again before activation. Each replacement uses a flushed temporary file in the same directory. The reader checks the release digest, identity, report, policy and selected kernels. These checks detect accidental corruption. They do not authenticate an untrusted directory. Only load trusted models and state.

During serving, file identity and size, modification metadata, device description and the active pointer provide a cheap change signal. A changed signal triggers full fingerprinting before loading a new runtime. A model change that fails validation blocks inference on the changed inputs. If a new release has been published by another writer, the server loads it instead of publishing a duplicate. Use `ensure` to force a full identity check or `ensure --force` to retune regardless.

The service is one foreground process on loopback with one GPU owner. The optional dispatcher groups compatible requests while keeping unrelated callers’ prompts and replies separate. It is intended for local use. Production authentication, fleet orchestration, rolling upgrades and multi-GPU sharding are outside its scope.

### Two plans on a single Mac

The optional [two-plan runtime](../../kernellab_profiles.py) checks both deployment identities before attaching a second compiled runner to the first runner’s MLX backend. Both layouts stay resident. For each plan a verification call with its target width must pass a startup check with both layouts loaded. The process enforces the more restrictive allocator peak limit and blocks a request if either input identity changes during generation. The limit is checked after measurement and cannot prevent an allocation failure.

The dispatcher groups equal-cap single requests in arrival order. A group at least as large as the burst width uses that plan. Smaller groups use the batch-one plan. The server reports the release it used. A shadow mismatch causes both routes to use the serial model for that burst release in this process. The dashboard can inspect either report independently of the route used for generation.

The [mixed replay](../../scripts/mixed_replay.py) runs both fixed controls and the automatic policy on the same loopback server. Only the experiment can pin a route. Choosing a control leaves both layouts in memory, which holds the resident model and the memory available to the allocator constant. The [lifecycle tests](../../tests/test_profiles.py) check compatibility failures, memory limits, quarantine, dispatch, changed workloads and simulated device changes.

## Testing a deployment

With both pinned models in `assets/`, run the optional integration tests from the repository root.

```sh
KERNELLAB_TEST_ASSETS="$PWD/assets" python -m unittest tests.test_accelerator tests.test_start_live -v
```

The [checkpoint test](../../tests/test_accelerator.py) starts with Qwen and generates a reference answer. It swaps a model symlink to SmolLM2, requires a new release, checks the independent answer on the new checkpoint, refuses an invalid quality update, verifies stale rollback rejection, then retunes and rolls back a compatible release. All test state lives in a temporary directory. No assets are fetched. This exercises a model change on one physical device. The [unit tests](../../tests/test_deployment.py) separately simulate a change in device identity.

The [launcher test](../../tests/test_start_live.py) opens a fresh deployment through `python -m kernellab_start` and talks to the local HTTP server. It replaces the workload file, waits for the idle poll to activate a new release and sends a prompt. An impossible answer check must then make health and generation return HTTP 503. Restoring the last valid workload must restore the same answer and release. The process exits at the end of the test.

On Apple silicon the launcher suite also runs a two-client server. It swaps the checkpoint from Qwen to SmolLM2 while the server is idle. The test requires the deployment ID and model hash to change while the workload, client count and queue window remain fixed. It then verifies HTTP 503 on an impossible quality check and recovery of the second release after the input is repaired.

The [MLX](../../kernellab/notices/MLX-LICENSE) and [MLX-LM](../../kernellab/notices/MLX-LM-LICENSE) notices are included with the package.
