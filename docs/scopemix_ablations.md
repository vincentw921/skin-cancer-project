# ScopeMix: four single-factor ablations

The reference is the completed five-seed single-3×3 ScopeMix experiment on skin
cancer with frozen DINOv3 ViT-B/16. These experiments each change one feature;
they do not cumulatively combine the proposed modifications.

| CLI ablation | Only change from reference | Adapter parameters |
| --- | --- | ---: |
| Reference (omit flag) | Independent 3×3 DWConv, eight-group PWConv, post-GroupNorm, scalar alpha | 920,843 |
| `late_groups4` | PWConv groups 8 → 4 in the last three adapters | 1,142,027 |
| `token_layernorm` | Replace GroupNorm with channel LayerNorm independently at each spatial location, in all adapters | 920,843 |
| `channel_scale` | Replace 11 scalar alphas with 11 × 768 channelwise alphas | 929,280 |
| `late_kernel5` | DWConv kernel 3×3 → 5×5 in the last three adapters | 957,707 |

All counts include residual scales and exclude the 5,383-parameter head.
“Last three” means adapter indices 8, 9, 10, corresponding to transformer blocks
9–11 with one-based numbering. Block 12 has no patch-only output adapter because
it could not affect the final CLS token. These are fixed local ablations; no
telescopic width schedule or depth sharing is used.

LayerNorm normalizes only the 768 channels of each token, with affine parameters
and the existing LayerNorm2d epsilon of 1e-6. GroupNorm's epsilon is 1e-5.
Both remain after DWConv and PWConv. Channelwise alpha starts at 1e-4 everywhere,
as scalar alpha does, and keeps the same 1e-4 learning rate.

All runs use seeds 0–4, 100 epochs, 384×384 inputs, batch size 16, adapter LR
1e-2, head/alpha LR 1e-4, AdamW weight decay 1e-4 and the original augmentation,
split, loss, schedule and best-validation-checkpoint selection. GPU assignments
can differ between runs. Head initialization and the data RNG remain matched
for a seed despite different adapter parameter counts.

```sh
.venv/bin/python src/main_avg.py --dataset skin_cancer \
  --adapter-mode independent --dw-design single --scopemix-ablation late_groups4 \
  --epochs 100 --image-size 384 --batch-size 16 \
  --adapter-lr 0.01 --head-lr 0.0001 --seeds 0 1 2 3 4 --gpu-ids 0 1 4 5 6
```

Use a different ablation name for each experiment. The ablation flag rejects
non-DINOv3 models, published baseline methods, shared adapters and multiscale
kernels. The saved `model` configuration includes the layer overrides or
`adapter_scale_mode="channel"`; reconstruct with those settings before loading
a checkpoint. The worker receives the flag and the summary records a distinct
method name for each ablation.

The [background suite](../runs/skin_cancer_dinov3_comparison/additional_runs/scopemix_ablations_20261119T021733Z/README.md)
runs methods in table order, with five seeds concurrently for each method. Its
report updates after each completed method and compares all metrics against the
original ScopeMix baseline, including paired per-seed differences. These are
exploratory test-set comparisons; differences alone do not establish statistical
significance or independently confirmed improvements.

## DWConv / PWConv / GroupNorm component ablation

The component study uses the same HAM10000 ViT-B/16 protocol and reuses the
original ScopeMix result. Three additional CLI variants isolate the components:

| CLI ablation | Depthwise 3×3 | Grouped PWConv G=8 | Post-GroupNorm | Adapter parameters |
| --- | --- | --- | --- | ---: |
| `dwconv_only` | Yes | No | No | 84,491 |
| `dwconv_groupnorm` | Yes | No | Yes | 101,387 |
| `dwconv_pwconv` | Yes | Yes | No | 903,947 |
| Reference (omit flag) | Yes | Yes | Yes | 920,843 |

The counts include the eleven residual scales and exclude the 5,383-parameter
head. The archived experiment named `dwconv_control` contains all three
components, so it is not a DWConv-only reference. The new DWConv-only run
supplies that missing reference. Each new configuration uses five seeds,
100 epochs, and the original validation-accuracy checkpoint selector.

The [component study](../runs/skin_cancer_dinov3_comparison/additional_runs/component_ablation_20261210T232830Z/README.md)
contains the execution manifest, comparison report, and measured GPU memory
for the baseline methods and ScopeMix parameterizations.
