# HAM10000 DINOv3-Base component ablation

Three new configurations, each with seeds 0–4, plus the original completed ScopeMix reference:

| Configuration | 3×3 DWConv | PWConv G=8 | Post-GroupNorm |
| --- | --- | --- | --- |
| DWConv only (new rerun) | Yes | No | No |
| DWConv + GroupNorm (new) | Yes | No | Yes |
| DWConv + PWConv (new) | Yes | Yes | No |
| ScopeMix (reused original) | Yes | Yes | Yes |

The archived `dwconv_control` also has PWConv and GroupNorm, so it is not a pure DWConv-only result. The user authorized rerunning DWConv-only if its original result could not be found. The ScopeMix reference is `../scopemix_20261116T193803Z/experiments/skin_cancer/independent`.

Protocol: frozen DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`), eleven independent patch adapters, image size 384, batch 16, 100 epochs, adapter LR 1e-2, head/residual-scale LR 1e-4, AdamW weight decay 1e-4, scalar residual scale initialized to 1e-4, no adapter/head dropout, no telescoping, original cosine warm-restart schedule and label smoothing. The original dataset module and training loop are byte-identical; metadata SHA256 matches the original ScopeMix launch. Original validation-accuracy checkpoint selection is preserved.

Execution: one configuration at a time; five concurrent seeds pinned to physical GPUs 0–4. GPUs 5–7 continue their existing low-data queue. Training starts only after all memory profiles pass. Old GPU 0–4 experiments and the downstream spatial-baseline queue were stopped/cancelled separately; they will not restart automatically.

- [Memory measurements](memory_report.md) / [CSV](memory_report.csv)
- [Ablation comparison](comparison.md) / [CSV](comparison.csv)
- [Manifest](experiments/manifest.json)
- [Status](status.json)
- [Preflight](preflight.json)

Frozen source hashes are checked before launch. A nonempty output directory is never overwritten. To stop this study, send SIGTERM to the PID in `queue.pid`.

## Completion-check repair

The DWConv-only training completed successfully, but its scheduler stopped on a missing `history_seed0.jsonl` check. Accuracy-only training does not emit these files. The scheduler now validates final epochs in the log, checkpoints, and aggregate metrics against per-seed metrics. The completed run was preserved and the remaining two configurations resumed. Repair evidence is in `queue_revisions/20261211T033449Z`.
