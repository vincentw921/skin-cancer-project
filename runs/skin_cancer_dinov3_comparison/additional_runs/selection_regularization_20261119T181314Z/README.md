# AdaptFormer vs DWConv: selection, scale and dropout

Four fresh training configurations, each with seeds 0–4, 100 epochs, DINOv3
ViT-B/16, skin cancer, 384×384 and batch size 16:

| Order | Configuration | Scale | Adapter dropout |
| --- | --- | --- | --- |
| 1 | AdaptFormer | Fixed 0.1 | 0.1 |
| 2 | DWConv control | Learned scalar, init 1e-4 | 0 |
| 3 | DWConv scale ablation | Learned scalar, init 0.1 | 0 |
| 4 | DWConv dropout ablation | Learned scalar, init 1e-4 | 0.1 |

Each training trajectory saves both best-validation-accuracy and
best-validation-macro-F1 checkpoints. Test metrics for both checkpoints are
evaluated after training and logged separately, giving eight report rows.
Ties retain the earliest epoch. These are independent ablations, not cumulative
changes. DWConv keeps the original single 3×3 design and eight-group PWConv.

- [Queue status](status.json) and [queue log](logs/queue.log).
- [Comparison table](comparison.md), [CSV](comparison.csv), and
  [paired per-seed differences](paired_deltas.json), updated as methods finish.
- [Manifest](experiments/manifest.json): commands, settings, states and GPU assignments.
- [Preflight results](preflight.json) and [test log](logs/tests.log).
- `logs/<method>.log`: both validation selection metrics per epoch and both test evaluations.
- `experiments/skin_cancer/<configuration>/`: two checkpoints per seed,
  validation history, separate seed metrics, and summaries containing both selectors.
- `source_snapshot/src/`: code used by all four configurations, with hashes in
  [launch.json](launch.json).

Five seeds run in parallel; configurations run sequentially. Each configuration
waits for five idle GPUs. The queue records failed runs and continues to the next.
AdaptFormer adapter LR remains 1e-3, DWConv adapter LR 1e-2, and head/alpha LR 1e-4.
DWConv dropout is elementwise, after GroupNorm and before alpha. AdaptFormer
dropout is after ReLU and before its up-projection; it is explicitly active in training.

[Full implementation and selection details](../../../../docs/selection_regularization.md).
