[KernelLab Eval](../README.md) / Study records

# Study records

These directories keep the inputs, scripts and logs used for the [experiments](../docs/experiments.md). The installable evaluator lives in [kernellab_eval](../kernellab_eval). Start with the [reproduction commands](../docs/reproduction.md) to run a study.

| Location | Purpose |
|---|---|
| [checkpoints](checkpoints) | Read pinned DataDecide archive ranges and build the seed 14 profile. |
| [checkpoints/suite](checkpoints/suite) | Apply the fixed test order to seed 15. |
| [checkpoints/replication](checkpoints/replication) | Add seed 2 and compare the order, within-task stopping and control policies. |
| [checkpoints/scale](checkpoints/scale) | Recover the larger task-level panel and evaluate the checkpoint windows. |
| [gate](gate) | Reconstruct the deterministic question ordering used in the original batch study. |
| [prompts/harness](prompts/harness) · [prompts/arc](prompts/arc) | Pin the scoring code, models, tokenizer and example selection. |
| [prompts/integrated](prompts/integrated) | Supply the original prompt scores and previous subject runtimes. |
| [prompts/prompt_ci](prompts/prompt_ci) | Run the three prompt variants and verify the scored outputs and timings. |
| [prompts/replication](prompts/replication) | Repeat the same prompt protocol after packaging and preserve all observations. |

Several scripts are retained because the study checks their exact file hashes. Their internal paths and earlier experimental entry points reflect the original workspace. Use the [current command line](../docs/usage.md) for new evaluations.
