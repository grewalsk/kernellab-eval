[KernelLab Eval](../../docs/evaluation.md) / Data

# Checkpoint data

These files contain derived counts from **AI2 DataDecide**, made available under the [Open Data Commons Attribution License 1.0 (ODC-By)](https://opendatacommons.org/licenses/by/1-0/). Attribution applies to the derived checkpoint counts, examples, results and figures. The underlying evaluation tasks retain their own terms. No checkpoint weights or question text are included.

- [AI2 DataDecide evaluation results](https://huggingface.co/datasets/allenai/DataDecide-eval-results/tree/9919b5a0e61e57a85021263918fa82d6ceaee038) supply the task totals. See the [file hashes](../../studies/checkpoints/scale/source.json).
- [AI2 DataDecide evaluation instances](https://huggingface.co/datasets/allenai/DataDecide-eval-instances/tree/23f3b2e186ca6c39026e3efa00e4af397680c075) supply the fixed 16-question batches. The archive is read in verified ranges.
- Magnusson et al. (2025), [DataDecide](https://arxiv.org/abs/2504.11393), describe the training runs.

## Files

`counts.json` stores a list of task names, task sizes, source metadata and a `cohort` array. Each entry has the training mix, model size, seed label and an ordered list of rows. Each row starts with the training step, followed by counts correct in `tasks` order. The five totals are reconstructed from `acc_per_char` and must reproduce the published accuracy within `1e-12`.

`batches.json` is indexed by seed and task. `size` is the number of questions. `steps` maps a training step to the count correct in each batch. Sort the zero-based item indices by the SHA-256 digest of the UTF-8 string `kl-gate-v1/<index>` and partition into groups of 16, retaining the last incomplete group. Only positive steps are used.

The two C4 10M histories under [examples](../../examples) use the `default` and `small aux 2` seed labels from the task archive. They demonstrate input formatting. The larger checkpoint study uses an entirely different history for prioritization.

Use the [reproduction guide](../../docs/reproduction.md#rebuild-the-checkpoint-data) to regenerate and compare these files.
