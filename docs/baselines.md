# DINOv3 comparison suite

These are DINOv3 classification ports of the referenced methods. They have been
checked with randomly initialized backbones, forward/backward passes, mixed
precision, and checkpoint round trips. Six methods have also completed the
five-seed skin-cancer comparison below. These are **not reproduced paper results**:
they use this repository's common training protocol without a method-specific
hyperparameter search. The port choices below belong in the experimental description.

ConvPass and Conv-Adapter also support `--model deit`, `--model ibot`, and
`--model swinv2` through `models/spatial_baselines.py`. These ports reuse the
same adapter operations and hyperparameters. ConvPass adds two parallel branches
per block (attention and MLP); Conv-Adapter adds one around the MLP. DeiT and iBOT
use normalized sublayer inputs. SwinV2 uses raw sublayer inputs, preserving its
native post-normalization and shifted-window attention; the adapter convolutions
cover the full stage grid. Stage widths, patch merging and mean pooling are
retained. ViT prefix tokens remain isolated 1×1 grids, and CLS supplies the head.
The iBOT port requires the cached checkpoints' zero stochastic-depth setting.

The [backbone comparison queue](../runs/spatial_baseline_backbones_20261208T234334Z/README.md)
uses HAM10000, existing base-model defaults and native input sizes (224 for DeiT/iBOT,
256 for SwinV2). These runs have their own frozen source snapshot and wait for
the existing DINOv3 cross-dataset/low-data work.

## Current skin-cancer experiment

The initial launch and continuation are consolidated in
[one experiment](../runs/skin_cancer_dinov3_comparison/README.md), with a single
verified source snapshot, unified manifest and
[results table](../runs/skin_cancer_dinov3_comparison/summary.md).
Both launches used identical code and matching training settings: DINOv3 ViT-B/16,
384×384 images, batch size 16, 100 planned epochs and seeds 0–4.

Linear probing, full fine-tuning, AdaptFormer, Convpass, Conv-Adapter and FreqFiT
completed all five seeds. Mona and LKA failed with NaN loss in every seed;
Telescopic never started. Failed methods have no completed test result. LKA's
five partial checkpoints remain; Mona's checkpoint directory was already absent
before consolidation, but its failure log is retained. The shared DWConv
follow-up was cancelled and is separate from this comparison.

## Methods and insertion points

All methods use the existing CLS-token classification head. Except for full
fine-tuning, every pretrained backbone parameter is frozen, including its norms.
Adapters and the head are trainable. Linear probing also keeps the backbone in
evaluation mode and extracts its features without recording gradients. Other
methods retain gradient flow through frozen layers and the existing backbone
training behavior. Adapter initialization does not advance the RNG used by data
augmentation or change head initialization.

| CLI method | Implemented operation and placement | Default configuration |
| --- | --- | --- |
| `linear_probe` | Frozen DINOv3; train the linear head, with the dataset's existing head dropout. | No adapters |
| `full_finetune` | Train the entire backbone and head. Alias for existing `--full-finetune`. | Existing full fine-tuning path |
| `adaptformer` | Linear down-projection, ReLU, dropout, zero-initialized up-projection. Parallel to the MLP; receives the unnormalized post-attention residual stream. | Width 64; dropout 0.1; fixed scale 0.1 |
| `convpass` | Down-projection, QuickGELU, 3×3 convolution, QuickGELU, dropout, zero-initialized up-projection. Separate branches parallel to attention and MLP, receiving their normalized inputs. | Width 8; dropout 0.1; fixed scale 1; identity spatial-convolution initialization |
| `mona` | Learned mixture of LayerNorm and raw input, down-projection, averaged 3/5/7 depthwise convolutions with residual, pointwise convolution with residual, GELU, dropout, up-projection. Separate sequential adapters after attention and MLP residual additions. | Width 64; dropout 0.1; linear weights truncated-normal std 0.02 |
| `conv_adapter` | Reference Design 2 v4: grouped spatial down-projection, ReLU, pointwise up-projection, learned channel scale. A branch parallel to the ViT MLP, receiving its normalized input. | Reduction 16; 3×3 kernel; groups = bottleneck width |
| `telescopic` | Separate sequential corrections of the attention and MLP outputs, before each residual addition: bias-free down-projection, LayerNorm, SiLU, dropout, bias-free up-projection, learned scale. | Base dimension 64; dropout 0.1; initial scale 0.1; depth-dependent bottlenecks |
| `freqfit` | Learned complex frequency weights, inverse FFT, channel scale/shift, residual addition to patches before each block. | 1D FFT along flattened patch positions; one filter per block |
| `lka` | Down-projection, GELU, sum of large and small depthwise convolutions, GELU, dropout, up-projection. Sequential after attention and MLP residual additions; the two calls **share one adapter within each block**. | Width 16; kernels 51 and 5; dropout 0.1; linear std 0.01; Kaiming-normal convolutions |

The published Telescopic baseline is separate from the removed allocation
schedule in `models/adapters.py`. For block index `i` starting at zero and depth
`L`, its requested width is `max(8, int(base_dim * (i + 1) / L * 0.5))`; the
adapter clamps this to `max(8, min(requested, hidden_size // 4))`. The default
12-block ViT-B widths are `[8, 8, 8, 10, 13, 16, 18, 21, 24, 26, 29, 32]`.

## Port choices to report

- **DINOv3:** preserve its RoPE, layer scales, normalization, residual connections,
  and stochastic-depth operations. Telescopic corrections receive sublayer
  outputs after DINOv3's layer scale. Its original CLIP blocks have no equivalent
  layer-scale operation.
- **CLS and register tokens:** Convpass and the Mona/Conv-Adapter ports filter
  each prefix token as its own isolated 1×1 grid using the same convolution
  weights. Prefix tokens are never placed into the patch grid or convolved with
  one another. Convpass's original implementation does this for CLS; extending
  it to registers and to Mona/Conv-Adapter is a port decision. LKA's prefixes
  bypass spatial convolutions but receive the projections, as its original CLS
  does. FreqFiT leaves all prefixes unchanged.
- **Conv-Adapter:** its source is a CNN method; placing its Design 2 v4 module
  parallel to a ViT MLP is an explicit adaptation. This is not a published
  DINOv3 implementation or the Convpass three-convolution design.
- **Telescopic:** only the vision-adapter operation is ported. Apply it throughout
  DINOv3's depth, rather than only CLIPSeg's extracted vision layers. There are
  no language, conditioning, or segmentation-decoder adapters. The public source
  used here is the inference implementation, not a released training pipeline.
- **FreqFiT:** use `GlobalFilter`'s 1D token FFT, not the repository's optional 2D
  variant. The referenced MAE implementation also filters patches after the
  final block before patch pooling. With this repository's CLS pooling that
  last patch-only filter cannot affect predictions, so it is omitted. Frequencies
  are resolution-specific; the configured image size must match the input.
  FFTs run in float32 under autocast to support non-power-of-two patch counts.
- **LKA:** use `vit/dka_vit.py`, whose actual large kernel is 51 despite a stale
  source comment saying 31. The repository contains other widths and variants;
  this is one specified variant, not a claim that all released scripts use it.
  Preserve its final block too: its spatial filters at that last block cannot
  influence CLS, although its shared projections still can. Parameter totals
  count those filters, consistent with constructing the full reference layout.
- **Training:** these ports share this repository's datasets, splits, augmentation,
  loss, optimizer, schedule, head and validation-selection rules. Original
  checkpoints, trainers, and published hyperparameter searches are not imported.

## Run an individual method

```sh
.venv/bin/python src/main_avg.py --dataset skin_cancer --method linear_probe
.venv/bin/python src/main_avg.py --dataset skin_cancer --method convpass
.venv/bin/python src/main_avg.py --dataset brain --method lka \
  --model-ckpt facebook/dinov3-vitb16-pretrain-lvd1689m \
  --baseline-config '{"bottleneck":16,"kernel_size":51}' --adapter-lr 0.001
```

`--method` is mutually exclusive with explicit `--adapter-mode`, `--lora-rank`,
and `--full-finetune`. Comparison adapters and linear probing currently require
`--model dinov3`; full fine-tuning remains supported for every existing model.
Invalid JSON, unknown settings, invalid kernel sizes and incompatible modes fail
before loading datasets or weights. Conv-Adapter also checks that its derived
bottleneck width divides the backbone width.

Defaults are AdamW with weight decay 1e-4, head LR 1e-4, backbone LR 2e-5,
comparison-adapter LR 1e-3, and existing DW-adapter LR 1e-2. DW residual scales
use the head LR. Override with `--head-lr`, `--backbone-lr`, `--adapter-lr`.
These are starting points, not method-specific optimum settings: use an equal
validation tuning budget and keep test data out of selection. All resolved
method settings and learning rates are saved in `config.json`.

## Multi-dataset table

```sh
# Write and inspect a plan; no model download or training.
.venv/bin/python src/benchmark_baselines.py --output-dir runs/reviewer_suite \
  --datasets skin_cancer brain chestmnist

# Execute that same plan. Each experiment runs its seeds concurrently;
# dataset/method experiments run sequentially.
.venv/bin/python src/benchmark_baselines.py --output-dir runs/reviewer_suite \
  --datasets skin_cancer brain chestmnist --run

# Collect completed results, including partial suites.
.venv/bin/python src/benchmark_baselines.py --output-dir runs/reviewer_suite --collect
```

The default matrix includes all nine requested methods, including **full
fine-tuning on every dataset**, and the `independent`, `shared`, and
`shared_modulated` spatial-adapter variants. It fixes ViT-B/16 across methods
and datasets; override `--model-ckpt` once for the entire suite. This avoids the
individual runner's historical ViT-B-on-skin / ViT-S-on-other-datasets default.
Within each dataset, epochs, resolution, batch size, seeds and data handling
match across methods. Dataset-specific epoch/resolution defaults still apply
unless overridden. The per-method adapter LR defaults above also still apply.

Without `--datasets`, the matrix covers the seven named datasets and all twelve
MedMNIST subsets: **228 experiments × five seeds = 1,140 training runs**. Choose
subsets with `--datasets` and `--methods`, or reduce `--seeds` with matching
`--gpu-ids`. This command does not start training unless `--run` is present.
Method-specific structural overrides can be supplied through, for example,
`--baseline-configs '{"adaptformer":{"bottleneck":32},"lka":{"bottleneck":16}}'`.

`manifest.json` records exact commands. Each experiment saves `summary.json`
(and the existing text summary, seed metrics, configs and best checkpoints).
Collection writes `results.csv` with dataset, method, completion status, metric,
mean, sample standard deviation, trainable parameter count, and seeds. Missing
experiments stay explicitly missing; archived failures and unstarted methods
retain their distinct statuses. They are never replaced with estimates.
Multilabel metrics keep their own names rather than being relabeled accuracy.
Existing nonempty experiment directories are rejected to prevent mixing runs.

Here “multi-dataset” means independently training and evaluating each dataset's
own classifier. It does not mean train-on-one/test-on-another transfer: that
requires defining source/target domains and compatible label mappings.

## Actual adapter budgets

For a 12-block DINOv3 ViT-B/16 (width 768), at 384×384 input, these are unique
trainable adapter parameters excluding the classifier head. The head adds
`769 * num_classes` parameters. FreqFiT's count changes with resolution.

| Method | Adapter parameters |
| --- | ---: |
| Linear probe | 0 |
| AdaptFormer | 1,189,632 |
| Convpass | 327,552 |
| Mona | 2,684,928 |
| Conv-Adapter | 544,320 |
| Telescopic, vision port | 655,212 |
| FreqFiT | 5,345,280 |
| LKA | 799,104 |
| Independent spatial adapters | 920,843 |
| Shared spatial bank | 99,083 |
| Shared spatial bank + modulation | 115,979 |

Full fine-tuning trains the loaded backbone plus head; the runner reports its
actual count. These numbers compare the specified port configurations, not
published budget-matched settings. The three spatial variants use eleven
useful patch-only insertion sites; the baseline layouts are described above.

## Source provenance

The source repositories were inspected at these commits. Local implementations
are adapted for DINOv3 and the token/pooling conventions above; the original
training repositories are not runtime dependencies.

| Method | Reference file | Commit |
| --- | --- | --- |
| [AdaptFormer](https://github.com/ShoufaChen/AdaptFormer) | `models/adapter.py`, `models/custom_modules.py`, `main_image.py` | `6967d676c1a5e5a11be2e2768a6e5c604bb043ed` |
| [Convpass](https://github.com/JieShibo/PETL-ViT) | `convpass/convpass/vtab/convpass.py` | `026e4f12cfbe1e46bfb4d3ed5ba09f2d9f83e91e` |
| [Mona](https://github.com/Leiyi-Hu/mona) | `Swin-Transformer-Classification/mmcls/models/backbones/swin_transformer_mona.py` | `5deeac9f4fc5e788b7fa0132ec568cd256afca12` |
| [Conv-Adapter](https://github.com/Hhhhhhao/Conv-Adapter) | `models/tuning_modules/conv_adapter.py`, `models/backbones/resnet.py` | `97e1fc87f8fc0127d5e419ce3b2cb16f42657e75` |
| [Telescopic Adapters](https://github.com/Ujjwal238/Telescopic_adapters) | `infer_single.py` | `4eb812ec3255dcba43bbefa2a8dc30ee1f49997b` |
| [FreqFiT](https://github.com/tsly123/FreqFiT) | `src/models/gfn.py`, `src/models/vit_backbones/vit_mae_freqfit.py` | `fe72c1d653aecf39d6d6b404ea286450f2980928` |
| [LKA](https://github.com/misswayguy/LKA) | `vit/dka_vit.py` | `4737e8bfb710df1e5ccd0b575060c2ce37d3a346` |

The LKA citation supplied in the request (`2512.13855`) actually identifies
[Telescopic Adapters](https://arxiv.org/abs/2512.13855). Use LKA's
[accepted MICCAI 2025 paper](https://papers.miccai.org/miccai-2025/0503-Paper2911.html).
Its separate arXiv record, `2506.19118`, carries a withdrawal note; the accepted
proceedings version is the reference used here.

Reference license notices are retained in [licenses](licenses): AdaptFormer and
Convpass are MIT, Mona's referenced implementation is Apache-2.0, and FreqFiT's
repository is CC BY-NC 4.0. No license file was found in the inspected
Conv-Adapter, Telescopic, or LKA snapshots; their repositories are cited as
algorithm references and their source files are not vendored here. This document
does not assign a license to those upstream repositories. See the retained
notices when reusing code informed by licensed implementations.

Tests run in the existing environment with PyTorch 2.12.1+cu130 and Transformers
5.12.0. They use CPU and synthetic data, including DINOv3 register tokens.
Full-resolution CUDA training completed for the six methods listed above;
Mona and LKA require numerical-stability investigation before further comparison.
The seven adapter operations were additionally compared against the pinned
reference classes with matched weights in evaluation mode: both outputs and
input gradients matched (absolute tolerance 2e-6, relative tolerance 2e-5).
That check covers the source-compatible token layouts, not the DINOv3-specific
placement, register-token extensions, or equivalence of training results.
