# Classifier experiments

Multi-seed experiments use a single entry point, `src/main_avg.py`. Run from the
repository root with the existing research environment:

```sh
.venv/bin/python src/main_avg.py --dataset skin_cancer
.venv/bin/python src/main_avg.py --dataset brain --full-finetune
.venv/bin/python src/main_avg.py --dataset skin_cancer --model deit --lora-rank 16
.venv/bin/python src/main_avg.py --dataset chestmnist
.venv/bin/python src/main_avg.py --dataset medmnistv2 --medmnist-dataset pathmnist
```

`--dataset-type` is an alias for `--dataset`. The old dataset/model-specific
`main_*_avg.py` files have been replaced. Single-run trainers and visualizers remain available in `src/`.

## Datasets and defaults

| Dataset | Epochs | DINOv3 image size | DINOv3 backbone |
| --- | ---: | ---: | --- |
| `skin_cancer` | 100 | 384 | ViT-B/16 |
| `gi` | 50 | 384 | ViT-S/16 |
| `brain` | 100 | 384 | ViT-S/16 |
| `chest` | 30 | 512 | ViT-S/16 |
| `eye_cancer` | 100 | 384 | ViT-S/16 |
| `lung_cancer` | 100 | 384 | ViT-S/16 |
| `breast_cancer` | 20 | 224 | ViT-S/16 |
| `medmnistv2` | 50 | 224 | ViT-S/16 |

MedMNIST defaults to `pathmnist`. You can select any of its 12 subsets directly
with `--dataset`: `pathmnist`, `chestmnist`, `dermamnist`, `octmnist`,
`pneumoniamnist`, `retinamnist`, `breastmnist`, `bloodmnist`, `tissuemnist`,
`organamnist`, `organcmnist`, or `organsmnist`.

ChestMNIST uses multilabel sigmoid predictions, weighted binary cross-entropy,
and validation AUROC for checkpoint selection. Other datasets use softmax,
label-smoothed cross-entropy, and validation accuracy. Dataset loading,
transforms, splits, and epoch training come from the existing single-run modules.
Their data paths and download requirements still apply.

## Models and run options

`--model` accepts `dinov3` (default), `deit`, `vit`, `mae`, `ibot`, and `swinv2`.
The non-DINOv3 models retain their former base-model checkpoints and 224-pixel
inputs (256 for SwinV2). `--model-ckpt` and `--image-size` override those defaults;
choose a resolution supported by the selected model.

`--method convpass` and `--method conv_adapter` also support DeiT, iBOT and
SwinV2. The [backbone comparison queue](runs/spatial_baseline_backbones_20261208T234334Z/README.md)
runs both methods on HAM10000 with frozen backbones and five seeds, following the existing
DINOv3 queues. See [port details](docs/baselines.md) for SwinV2's distinct
post-normalization and spatial-grid handling.

The default adapter mode is `independent`: each insertion point has its own
filter bank. Select `--adapter-mode shared_modulated` for one learned filter bank
with local channel scale/shift, or `--adapter-mode shared` to omit that extra
modulation. All three modes keep separate normalization and residual α per layer.
The averaging runner uses affine GroupNorm after the convolutions in all modes.
`--full-finetune` and `--lora-rank 16` remain available; they are mutually
exclusive with an explicit `--adapter-mode`.

Runs default to batch size 16 and seeds 0–4 on CUDA devices 0–4, one subprocess
per seed. Override these without editing source:

```sh
.venv/bin/python src/main_avg.py --dataset gi --seeds 0 1 --gpu-ids 2 3 --epochs 10 --batch-size 8
```

Seed and GPU lists must have matching lengths. Device IDs are relative to
`CUDA_VISIBLE_DEVICES` when it is set. Python, NumPy, and PyTorch are seeded per
worker; CUDA operations can still be nondeterministic.

Outputs go to a timestamped directory under the repository's `runs/`, regardless
of the working directory. `--output-dir` can select a new or empty directory.
Each run saves `config.json`, `best_seed<N>.pt`, per-seed metric JSON files, and
`summary.txt` with mean and sample standard deviation. The mode is included in
the run name and saved config. Adapter runs also report unique trainable filter,
normalization, modulation, and residual-scale parameter counts; tied parameters
are counted once. Final test metrics use
the best validation checkpoint. Failed workers prevent an aggregate summary.

## Reviewer comparison methods

The [eight-dataset DWConv-control queue](runs/dwconv_control_cross_dataset_vits_20261208T203338Z/README.md)
covers the active rows of the supplied cross-dataset table with ViT-S/16, five
seeds per dataset, and both validation-accuracy and macro-F1 checkpoint selection.
A linked follow-up adds RSNA Pneumonia Detection and multilabel ChestMNIST after
the original eight datasets finish, for ten datasets total.

The new [AdaptFormer/DWConv selection and regularization experiment](docs/selection_regularization.md)
saves both validation-accuracy and validation-macro-F1 checkpoints and tests
DWConv's scalar initialization and adapter dropout separately.

The DINOv3 runner now supports `--method` with `linear_probe`, `full_finetune`,
`adaptformer`, `convpass`, `mona`, `conv_adapter`, `telescopic`, `freqfit`, and `lka`.
These are DINOv3 ports with explicit insertion points and prefix-token handling.
The published Telescopic baseline is separate from the removed DW allocation
schedule. See [method details, sources, budgets, and port choices](docs/baselines.md).

```sh
.venv/bin/python src/main_avg.py --dataset skin_cancer --method adaptformer
.venv/bin/python src/main_avg.py --dataset skin_cancer --method linear_probe

# Plan a comparison with a common ViT-B/16 checkpoint across datasets.
.venv/bin/python src/benchmark_baselines.py --output-dir runs/reviewer_suite \
  --datasets skin_cancer brain chestmnist
```

Add `--run` to the benchmark command to execute it. The default method list
includes full fine-tuning, every requested baseline, and all three spatial-adapter
sharing modes. Use `--collect` with the output directory to generate `results.csv`
from completed runs. All runs now also save machine-readable `summary.json`.

The two skin-cancer launches are now one
[DINOv3 comparison experiment](runs/skin_cancer_dinov3_comparison/README.md),
with one source snapshot and a [combined results table](runs/skin_cancer_dinov3_comparison/summary.md).
Six methods completed all five seeds; Mona and LKA failed with NaN loss;
Telescopic never started. The archive preserves the available checkpoints and
both launch histories. Original run paths remain compatibility links.

## Shared {3,5,7} filters across all twelve layers

For the four single-kernel ScopeMix ablations (late channel mixing, token
LayerNorm, channelwise alpha, late 5×5 kernels), see
[the ablation settings and run](docs/scopemix_ablations.md).

The new DINOv3 preset adds a parallel {3,5,7} depthwise bank before every block,
followed by a grouped 1×1 mixer, layer-local GroupNorm and alpha. Select
`shared_modulated` for one trainable bank with local input scale/shift;
`shared` removes those extra vectors; `independent` uses a full bank per layer.
All three variants use the same twelve insertion points.

```sh
.venv/bin/python src/main_avg.py --dataset skin_cancer \
  --dw-design multiscale --adapter-mode shared_modulated

# Plan all three variants; add --run to execute the plan.
.venv/bin/python src/benchmark_baselines.py \
  --output-dir runs/shared_multiscale_comparison --datasets skin_cancer \
  --methods independent shared_modulated shared --dw-design multiscale
```

The ViT-B adapter budgets are 1,704,972 independent, 158,988 shared, and 177,420
shared with modulation, excluding the head. The modulated ViT-S budget is 70,284.
See [architecture, exact counts, experiments and prior work](docs/shared_multiscale.md).

## Single-kernel sharing (existing default)

The shared bank contains the depthwise convolution, grouped (or low-rank)
pointwise mixer, and optional spatial gate. These are the same trainable modules
at every equal-width insertion point. Each layer has its own normalization and α.
In `shared_modulated`, each layer also learns channel vectors `s` and `b`,
initialized to one and zero. For the default post-normalization, ungated branch:

```text
independent:       α_l · GN_l(PW_l(DW_l(GELU(x))))
shared:            α_l · GN_l(PW(DW(GELU(x))))
shared_modulated:  α_l · GN_l(PW(DW(GELU(s_l * x + b_l))))
```

Modulation precedes GELU so it cannot simply collapse into the affine GroupNorm
after the convolutions. `shared` removes only this extra input modulation;
it still has layer-specific GroupNorm and α. Identity initialization makes
`shared` and `shared_modulated` start with the same function for matched weights.
Adapter initialization uses an isolated CPU RNG context so all three modes leave
the classifier head initialization and subsequent data RNG matched for a seed.

With `--dw-design single`, the CLS-token classifiers retain their original insertion points: a 12-block ViT
has **11 adapters**, since a patch-only correction after the last block cannot
reach the CLS output. SwinV2 adapts every block and shares a separate bank within
each stage, because channel widths change between stages. No extra projection is
introduced to force incompatible widths to share weights.

Measured parameter budgets with 11 insertion points, a 3×3 depthwise kernel,
8 pointwise groups, affine GroupNorm, biases, and no spatial gate:

| Width | Independent | Shared + modulation | Shared |
| --- | ---: | ---: | ---: |
| 384 (ViT-S) | 257,675 | 39,563 | 31,115 |
| 768 (ViT-B; skin-cancer default) | 920,843 | 115,979 | 99,083 |

Counts include residual α and exclude the classifier head. Thus the modulated
mode uses about 6.5× fewer adapter parameters for ViT-S and 7.9× fewer for ViT-B.
These counts describe the existing 3×3 design; the {3,5,7} budgets are documented above.
For width C, L insertion points, and G pointwise groups, the shared filter count
is `F = C * (3*3 + 2) + C*C/G`. The totals are `L*(F + 2*C + 1)` for independent,
`F + L*(2*C + 1)` for shared, and `F + L*(4*C + 1)` for shared with modulation.
These reductions concern trainable parameters and optimizer state; the filters
are still applied at every insertion point, so they do not imply equal FLOP or
latency reductions.

Run the three-way experiment with identical dataset, backbone, seeds, epochs,
resolution, and optimization settings:

```sh
for mode in independent shared_modulated shared; do
    .venv/bin/python src/main_avg.py --dataset skin_cancer --adapter-mode "$mode"
done
```

This runs each five-seed experiment sequentially, using devices 0–4 by default.
Set `--model` or `--model-ckpt` consistently across modes to compare other
backbones. Compare paired per-seed test metrics, their variability, and the
reported trainable parameter counts. Choose an acceptable performance margin
before evaluating the test set; similar means alone do not establish equivalence.
No full dataset training results for these modes are included yet. The motivation
is a testable shared-correction hypothesis, not proof that every layer wants the
same correction.

Related work: [VeRA](https://arxiv.org/html/2310.11454v2) shares frozen random
projection matrices across layers and learns local scaling vectors.
[AdaRoute, §3.2](https://arxiv.org/html/2602.06862v1) shares expert centers and
also dynamically generates depthwise spatial kernels from them. Consequently,
claiming that AdaRoute does not share spatial parameters would be incorrect.
The specific comparison here is one learned, static spatial bank with local
modulation and no routing or input-dependent kernel generation. This distinction
is not a claim of priority across all prior work.

Checkpoints must be reconstructed with their saved `adapter_mode` before loading
weights. The state dictionary retains each layer's filter paths, with shared
storage; the model constructor restores the ties. Unsupported adapter config
keys are rejected instead of silently reinterpreting an old experiment.

## Cross-dataset and low-data comparisons

The [December comparison queue](runs/comparison_low_data_vits_20261208T232640Z/README.md)
adds LoRA rank 16 and ConvPass on the ten cross-dataset benchmarks, followed by
10/25/50/100% labelled-training-pool studies on HAM10000, PneumoniaMNIST,
BloodMNIST, BRISC2025, and PathMNIST with ScopeMix, ConvPass, LoRA, and full
fine-tuning. All use DINOv3 ViT-S/16, five seeds, and dataset-specific epoch counts
and resolutions. Identical full-data runs serve both study tables.

`src/main_avg.py --train-fraction 0.1` selects a nested, stratified training subset
matched by seed across methods; validation/test splits and preprocessing remain
fixed. `--record-training-subset` also records indices at 100% data. Subset indices,
class counts, and fingerprints are saved per seed. Epoch counts stay fixed, so
smaller subsets have fewer optimizer steps. `--lora-rank 16 --lora-lr 0.001`
explicitly sets the LoRA learning rate; without `--lora-lr`, existing runs retain
the backbone learning rate. The queue uses both accuracy/F1 checkpoint selection
for single-label datasets and AUROC selection for multilabel ChestMNIST.

Queue preparation and GPU/data preflight are in `scripts/prepare_comparison_study.py`
and `scripts/study_preflight.py`; the frozen queue records exact commands and
waits for the existing DWConv and RSNA/ChestMNIST queues to finish.

## Cleanup

Removed the unused SAM and SwinFatNet segmentation implementations and their
obsolete segmentation entry points, plus the unused legacy ResNet, PatchVIT,
and standalone ViT wrapper. Active classifier families, auxiliary models,
active datasets, checkpoints, and historical results are retained.

The unused `segmentation_train_images`, `segmentation_train_masks`,
`segmentation_test_images`, and `segmentation_test_masks` directories were removed
with the retired segmentation workflow. The auxiliary training and visualization,
debug-overfit, and adapter-scale reporting scripts have also been removed.
`segmentation_masks` is retained from the former auxiliary experiments.
The classification images, cleaned metadata, original ground
truth (used by `src/visualize.ipynb`), lung-cancer data, and shared
`ham10000_dataset` helpers are still used.

## Checks

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The tests cover dataset defaults, model modes, worker argument propagation,
single-label and multilabel metrics, best-checkpoint evaluation, summaries, and
worker failures using synthetic data. Adapter tests cover sharing, gradient
accumulation, identity modulation, mixed precision, parameter budgets, optimizer
state, and checkpoint restoration. Classifier integration tests exercise tiny
random backbones through forward/backward passes for all six model choices.
Baseline tests cover all nine methods, frozen-backbone behavior, optimizer
coverage, mixed precision, checkpoint restoration, frequency responses, prefix
token isolation, worker arguments, and benchmark result collection.
They use the existing PyTorch, NumPy, scikit-learn, transformers, and timm
environment, but no GPU or downloaded model weights.
