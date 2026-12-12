# ScopeMix — single 3×3, no telescoping

Additional run for the [DINOv3 comparison](../../README.md).

Frozen DINOv3 ViT-B/16 on skin cancer, 384×384, batch size 16, 100 epochs,
seeds 0–4 on five idle GPUs in parallel. The detached queue waits until five
GPUs have no compute processes and low memory use/utilization.

Architecture: eleven independent, full-width patch-grid adapters parallel to
transformer blocks 0–10. Each applies GELU → 3×3 depthwise convolution → 1×1
pointwise convolution with eight groups → affine GroupNorm (eight groups),
scaled by a learned layer-specific alpha initialized to 1e-4. No telescoping,
sharing, channel shuffle, or spatial gating. CLS/register tokens bypass adapters.
Adapter branches compute in float32 under autocast.

Adapter parameters: 920,843; trainable classifier head: 5,383; total: 926,226.
AdamW: adapter LR 1e-2, head/alpha LR 1e-4, weight decay 1e-4. This preserves
the existing DW-adapter default LR, which differs from the baseline adapters'
1e-3. Splits, augmentation, loss, validation selection and schedule use the same
runner protocol. Exact settings and code hashes are in launch.json and the
source_snapshot directory. The runner records the method as `independent` with
`dw_design=single`; ScopeMix is this run's descriptive name.

Status: [status.json](status.json). Logs: [queue](logs/queue.log),
[training](logs/training.log). Outputs: experiments/skin_cancer/independent/.
The runner generates five seed metrics plus mean/sample-SD summary on completion;
the queue then collects experiments/results.csv. Training has not completed just
because this directory exists; consult status.json.
