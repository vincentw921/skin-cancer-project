# AdaptFormer vs DWConv: checkpoint selection and regularization

The new experiment trains four configurations, each with seeds 0–4 on skin
cancer using frozen DINOv3 ViT-B/16. Two checkpoints are selected from each
training trajectory, giving eight configuration/selection combinations.

| Configuration | Residual scale | Adapter dropout |
| --- | --- | --- |
| AdaptFormer | Fixed 0.1 | 0.1, after ReLU and before up-projection |
| DWConv control | Learned scalar per adapter, initialized to 0.0001 | 0 |
| DWConv scale ablation | Learned scalar per adapter, initialized to 0.1 | 0 |
| DWConv dropout ablation | Learned scalar per adapter, initialized to 0.0001 | 0.1, after GroupNorm and before residual scaling |

AdaptFormer's forward explicitly invokes `nn.Dropout(0.1)` and multiplies its
output by the fixed scale. Its up-projection is zero-initialized. DWConv has
randomly initialized convolutions, so setting its initial scale to 0.1 does not
make its initial function equivalent to AdaptFormer.

DWConv dropout is ordinary elementwise inverted dropout, disabled in evaluation;
it is not channel dropout or stochastic depth. The two ablations are separate.
All DWConv variants retain eleven independent 3×3 depthwise branches, eight-group
1×1 mixing, post-GroupNorm, unchanged widths and no telescoping. Each has 920,843
adapter parameters plus the 5,383-parameter head.

## Checkpoint selection

`--dual-checkpoint-selection` computes validation accuracy and macro F1 from a
single full validation pass every epoch. Macro F1 includes all seven class labels
with `zero_division=0`. Each criterion independently saves its best checkpoint;
strict improvement is required, so ties retain the earliest epoch.

The flag also supports other single-label datasets, using their full class list.
It rejects multilabel ChestMNIST, whose existing selection criterion is AUROC.
The [cross-dataset DWConv-control queue](../runs/dwconv_control_cross_dataset_vits_20261208T203338Z/README.md)
uses both selectors on all eight active datasets from the supplied table.

- `best_seed<N>.pt`: validation-accuracy selection, preserving the existing name.
- `best_macro_f1_seed<N>.pt`: validation-macro-F1 selection.
- `history_seed<N>.jsonl`: both validation metrics and their running best values.
- `.metrics_seed<N>.json`: test metrics for the accuracy-selected checkpoint.
- `.metrics_macro_f1_seed<N>.json`: test metrics for the F1-selected checkpoint.
- `summary.json`: both sets of five-seed metrics under `selection_results`,
  including selected epochs and the validation metrics at those epochs.
- `summary.txt` and training logs: explicitly labeled results for both selectors.

Test evaluation occurs after all training epochs, using each selected checkpoint.
The test set does not select checkpoints or break ties. Two selectors can choose
the same epoch; both results are still recorded. The legacy top-level `metrics`
in summary.json and the generic benchmark collector remain accuracy-selected;
use this experiment's `comparison.csv` to compare both selection rules.

## Training protocol

All configurations use 100 epochs, 384×384 images, batch size 16, the same fixed
7,010/1,001/2,004 train/validation/test split, existing augmentation, label-smoothed
cross-entropy and cosine warm-restart schedule. Head LR is 1e-4; DWConv alpha LR
is also 1e-4. Adapter LR retains the established per-method defaults: AdaptFormer
1e-3 and DWConv 1e-2. AdamW weight decay is 1e-4. The head has no dropout.

```sh
.venv/bin/python src/main_avg.py --dataset skin_cancer --method adaptformer \
  --dual-checkpoint-selection
.venv/bin/python src/main_avg.py --dataset skin_cancer --adapter-mode independent \
  --dual-checkpoint-selection
.venv/bin/python src/main_avg.py --dataset skin_cancer --scopemix-ablation scale_init_01 \
  --dual-checkpoint-selection
.venv/bin/python src/main_avg.py --dataset skin_cancer --scopemix-ablation dropout_01 \
  --dual-checkpoint-selection
```

These commands start immediately; select idle devices with `--gpu-ids`.
The [saved background experiment](../runs/skin_cancer_dinov3_comparison/additional_runs/selection_regularization_20261119T181314Z/README.md)
waits for five idle GPUs and executes configurations sequentially. Its report
includes paired per-seed differences between selectors, between each DWConv
ablation and control, and against AdaptFormer under the same selector.
