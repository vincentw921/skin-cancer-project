# Skin-cancer DINOv3 comparison

The initial nine-method launch and the three-method continuation are consolidated
here. Their source snapshots were byte-identical (excluding Python bytecode
caches), their dataset metadata hashes matched, and saved training settings agreed.

Protocol: DINOv3 ViT-B/16, 384×384, batch size 16, 100 planned epochs,
seeds 0–4, head LR 1e-4, adapter LR 1e-3, backbone LR 2e-5. The frozen-backbone
methods train their adapters and head; full fine-tuning trains the backbone too.
Training uses the saved FP16 autocast implementation. The parameter LR fields
are shared settings, but only groups with trainable parameters are optimized.

| Method | Status | Test accuracy (%) | Balanced accuracy (%) | Macro AUROC (%) |
| --- | --- | ---: | ---: | ---: |
| linear_probe | complete | 68.43 ± 0.54 | 72.54 ± 0.48 | 93.56 ± 0.10 |
| full_finetune | complete | 93.49 ± 0.21 | 86.34 ± 1.04 | 97.21 ± 0.60 |
| adaptformer | complete | 93.11 ± 0.23 | 86.72 ± 0.99 | 98.33 ± 0.22 |
| convpass | complete | 92.52 ± 0.50 | 86.17 ± 1.20 | 98.36 ± 0.38 |
| mona | failed | — | — | — |
| conv_adapter | complete | 91.11 ± 0.67 | 84.80 ± 0.74 | 97.95 ± 0.37 |
| telescopic | not_started | — | — | — |
| freqfit | complete | 88.74 ± 0.68 | 81.76 ± 1.56 | 98.22 ± 0.14 |
| lka | failed | — | — | — |

- [Metric table](summary.md) and [machine-readable results](experiments/results.csv).
- [Unified manifest](experiments/manifest.json) records method status, original
  commands, artifact provenance and shared protocol. This is an archive, with no
  automatic training or restart.
- `experiments/skin_cancer/<method>/` contains the method's saved artifacts.
  Completed methods retain all five checkpoints and per-seed test metrics.
- `source_snapshot/src/` is the single implementation actually used by both launches.
  `source_inventory.json` records file hashes. The current live repository also
  contains the later multiscale DWConv implementation.
- `archives/initial/` and `archives/remaining/` preserve both launch histories,
  logs, original manifests, statuses and settings. Old top-level run paths remain
  symlinks for compatibility. Archived method/source paths resolve to the shared
  canonical copies. Existing config files keep their original provenance paths.

Mona and LKA failed with NaN loss in all five seeds; their partial checkpoints
are not treated as completed results. Mona's method directory was already absent
when this consolidation began; its failure log is preserved. LKA's five early
checkpoints remain available. Telescopic was never started. The cancelled
multiscale follow-up is outside this baseline comparison and has no training results.

The consolidation checked each completed mean/sample SD against its five seed
metric files and preserved every available checkpoint inode, size and timestamp.
See `consolidation_plan.json` for the artifact inventory before relocation.

Method definitions and placement are explained in
[the implementation notes](../../docs/baselines.md).

Regenerate the CSV from the repository root:

```sh
.venv/bin/python src/benchmark_baselines.py --output-dir runs/skin_cancer_dinov3_comparison/experiments --collect
```

New training requires a new output directory; --run on this archive is rejected.

## Additional ScopeMix run

[ScopeMix: single 3×3 DWConv + grouped PWConv, no telescoping](additional_runs/scopemix_20261116T193803Z/README.md)
is a separate five-seed run attached to this comparison. It uses independent
adapters with GroupNorm and the existing DW learning rate (1e-2; head/alpha 1e-4).
Its [queue status](additional_runs/scopemix_20261116T193803Z/status.json) records
whether it is waiting for five idle GPUs, running, or finished. Its code snapshot
and output directory are separate from the historical nine-method archive above.

The ScopeMix baseline has completed all five seeds. The subsequent
[four single-factor ablations](additional_runs/scopemix_ablations_20261119T021733Z/README.md)
test later PWConv groups, token LayerNorm, channelwise alpha and later 5×5 kernels.
Their [comparison report](additional_runs/scopemix_ablations_20261119T021733Z/comparison.md)
updates as methods finish, using the completed ScopeMix baseline as reference.

The [selection and regularization experiment](additional_runs/selection_regularization_20261119T181314Z/README.md)
re-runs AdaptFormer and DWConv with two validation checkpoint selectors, plus
separate DWConv scale-initialization and dropout ablations. Its comparison report
keeps accuracy-selected and F1-selected test metrics separate.

## Component ablation and memory profile

[DWConv / GroupNorm / PWConv component study](additional_runs/component_ablation_20261210T232830Z/README.md) adds DWConv-only, DWConv + GroupNorm, and DWConv + grouped PWConv (G=8), using the original ScopeMix result as reference. It also records measured per-GPU memory for the original comparison methods and ScopeMix variants.
