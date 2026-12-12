# DINOv3-Base HAM10000 memory measurements

Measured on NVIDIA RTX A5000, DINOv3 ViT-B/16, 384×384, batch 16, seven classes. Values are per GPU/per seed. FP16 autocast training with FP32 model weights, gradients, and AdamW state; validation is FP32. One fixed real augmented HAM10000 batch (seed 0) was run through five full training updates per method in a fresh process, followed by validation. The optimizer state was materialized and at least three optimizer updates were verified. These are measured batch peaks, not historical whole-run peaks.

Allocated memory excludes unused PyTorch cache and CUDA-driver/context overhead. Reserved memory is included separately. Memory varies with input shape, software, and kernels; parameter count alone does not predict activation/workspace memory.

| Method | Trainable parameters | FP32 weights (MiB) | Peak training allocated (GiB) | Peak training reserved (GiB) | Peak validation allocated (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full fine-tuning | 85,665,799 | 326.79 | 5.097 | 5.219 | 1.674 |
| Linear probe | 5,383 | 326.79 | 0.595 | 0.729 | 0.685 |
| LoRA r=8 | 300,295 | 327.91 | 2.926 | 3.039 | 0.690 |
| LoRA r=16 | 595,207 | 329.04 | 2.933 | 3.047 | 0.694 |
| LoRA r=32 | 1,185,031 | 331.29 | 2.947 | 3.062 | 0.703 |
| ConvPass | 332,935 | 328.04 | 2.905 | 2.977 | 0.690 |
| ConvAdapter | 549,703 | 328.87 | 2.826 | 2.938 | 0.694 |
| FreqFit | 5,350,663 | 347.18 | 3.631 | 3.730 | 0.772 |
| DWConv only | 89,874 | 327.11 | 3.092 | 3.211 | 0.741 |
| Grouped ScopeMix G=16 | 520,722 | 328.75 | 3.699 | 3.816 | 0.748 |
| Grouped ScopeMix G=8 | 926,226 | 330.30 | 3.684 | 3.934 | 0.754 |
| Low-rank ScopeMix r=8 | 250,386 | 327.72 | 3.699 | 3.816 | 0.744 |
| Low-rank ScopeMix r=16 | 385,554 | 328.24 | 3.703 | 3.822 | 0.746 |
| DWConv + GroupNorm | 106,770 | 327.18 | 3.394 | 3.512 | 0.742 |
| DWConv + PWConv G=8 | 909,330 | 330.24 | 3.391 | 3.533 | 0.754 |

All spatial variants use eleven independent 3×3 depthwise branches, scalar residual scales initialized to 1e-4, no adapter/head dropout, and no telescoping. ScopeMix includes post-GroupNorm with eight normalization groups. Grouped variants change PWConv groups; low-rank variants use D→r→D pointwise factorization. DWConv-only disables both normalization and PWConv. LoRA adapts Q/V in all twelve blocks. ConvPass, ConvAdapter, FreqFit, full fine-tuning, and linear-probe parameter counts exactly match the archived original comparison.

Raw measurements and model settings are in `memory/*.json`; the reproducible benchmark is `profile_memory.py`. The original training code is frozen under `source_snapshot/src`.
