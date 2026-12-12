# Shared multiscale DWConv

Select `--dw-design multiscale` with DINOv3 to use the full {3,5,7} spatial
bank before every transformer block. `--adapter-mode` selects the three-way
ablation: `independent`, `shared`, or `shared_modulated`.

## Operation

For patch-grid input `x_l` at layer `l`, the modulated variant computes:

```text
z_l = GELU(s_l * x_l + b_l)
u_l = (DW3(z_l) + DW5(z_l) + DW7(z_l)) / 3
correction_l = alpha_l * GroupNorm_l(PW(u_l))

block_input = concatenate(prefix_tokens, flatten(x_l + correction_l))
output = frozen_transformer_block_l(block_input)
```

Each spatial branch is a full-width depthwise convolution with its own bias and
same-padding. They run in parallel on the same input, and their outputs are
averaged. `PW` is the existing 1×1 convolution with eight channel groups and a
bias. No bottleneck or width reduction is introduced. GroupNorm uses eight
groups and learned affine parameters; spatial gating and channel shuffle are off.

In the two shared modes, the three depthwise convolutions and pointwise mixer
are the same trainable modules at every depth. Each layer has its own GroupNorm
and scalar `alpha_l`. In `shared_modulated`, it also has channel vectors `s_l`
and `b_l`, initialized to one and zero. Their placement before GELU lets them
change the shared filter input beyond an output affine transformation. In
`shared`, these two extra vectors are absent. In `independent`, each layer owns
its own full filter bank and retains its own GroupNorm and alpha.

Alpha starts at 1e-4; convolutions use the standard PyTorch initialization.
The backbone is frozen. The shared bank, local parameters and classifier head
are trainable, and gradients through every use accumulate into the shared bank.
Adapter computation runs in float32 under autocast, then returns to the input
dtype. Optimizer parameter iteration counts each shared parameter once.

The correction is applied **before each of all twelve blocks** in ViT-S/B.
CLS and register tokens bypass the spatial bank, then participate in that
block's attention with the corrected patches. Consequently, the final adapter
can influence CLS too. Tests check gradients at all twelve insertion points.
The old single-kernel design still uses its eleven parallel insertion points;
use the multiscale independent variant as the controlled reference for this
experiment, since switching from the old design changes placement and kernels.

## Run the requested three-way comparison

One method:

```sh
.venv/bin/python src/main_avg.py --dataset skin_cancer \
  --dw-design multiscale --adapter-mode shared_modulated
```

Plan all three with the same ViT-B/16 checkpoint, five seeds and five GPUs:

```sh
.venv/bin/python src/benchmark_baselines.py \
  --output-dir runs/shared_multiscale_comparison \
  --datasets skin_cancer \
  --methods independent shared_modulated shared \
  --dw-design multiscale
```

Add `--run` to that same command to execute the methods sequentially, each with
seeds 0–4 on logical GPUs 0–4 in parallel. Set `CUDA_VISIBLE_DEVICES` to five
available devices first, or provide a matching `--gpu-ids` list. The benchmark
command itself does not wait for GPUs to become idle. To collect completed
experiments:

```sh
.venv/bin/python src/benchmark_baselines.py \
  --output-dir runs/shared_multiscale_comparison --collect
```

For skin cancer, defaults are 100 epochs, 384×384 images, batch size 16, adapter
LR 1e-2, and head/alpha LR 1e-4, using the existing loss, splits, augmentations,
validation selection and schedule. Use identical settings across all three
variants. The runner saves `kernel_sizes`, `adapter_mode`, `adapter_placement`,
and the design selection. The result CSV records `dw_design` to distinguish
single-kernel and multiscale results. Reconstruct checkpoints with the saved
constructor settings to restore both the sharing ties and insertion points.

The multiscale CLI preset currently targets DINOv3. The core adapter class also
accepts `kernel_sizes` programmatically; passing one kernel preserves the legacy
single-convolution checkpoint layout. `kernel_sizes` overrides `kernel_size`.
The generic DINOv3 constructor exposes `adapter_placement="pre_block"`; its
backward-compatible default is `"parallel"`.

## Exact parameter counts

Adapter-only counts include convolution biases, per-layer GroupNorm, modulation
where present, and alpha. For width `C`, depth `L=12`, and pointwise groups `G=8`:

```text
F = C * ((3² + 5² + 7²) + 3 + 1) + C²/G
  = 87*C + C²/G                          # one complete filter bank

independent      = L*(F + 2*C + 1)
shared           = F + L*(2*C + 1)
shared_modulated = F + L*(4*C + 1)
```

| Backbone | Independent | Shared without modulation | Shared with modulation | Independent / modulated |
| --- | ---: | ---: | ---: | ---: |
| ViT-S/16, C=384 | 631,308 | 61,068 | 70,284 | 8.98× |
| ViT-B/16, C=768 | 1,704,972 | 158,988 | 177,420 | 9.61× |

The seven-class skin-cancer head adds 2,695 parameters for ViT-S or 5,383 for
ViT-B. The roughly 65K proposal is close to the small model's scale, but it does
not describe the actual ViT-B budget with the current pointwise grouping.
The shared bank is still applied twelve times: reduced trainable parameters and
optimizer state do not imply a comparable reduction in inference FLOPs.

No accuracy-equivalence or efficiency-versus-accuracy claim follows from these
counts. Compare the paired five-seed results and select an acceptable performance
margin before using test results to assess the shared-correction hypothesis.

## Related work

[VeRA](https://arxiv.org/html/2310.11454v2) shares frozen random projection
matrices across layers and learns local scaling vectors.
[AdaRoute, Section 3.2](https://arxiv.org/html/2602.06862v1) generates dynamic
depthwise kernels from shared expert centers, so it does share spatial
parameters. The distinction explored here is a **single learned static spatial
bank with local modulation**, without routing or input-dependent kernels.
The claim that neither prior method shares spatial filters should not be used.

## Validation

Tests cover the averaged kernel response, unique parameter counts, shared-gradient
accumulation, identity modulation, optimizer/checkpoint restoration, mixed
precision, preservation of prefix tokens before attention, all twelve sites'
influence on CLS, CLI propagation and the three-method benchmark plan. All three
variants also passed a real-data CUDA training and validation step using the
cached pretrained ViT-B/16, 384×384 images, batch size 16, FP16 autocast during
training and the existing skin-cancer loaders/loss. No full training comparison
has been run for this design yet.
