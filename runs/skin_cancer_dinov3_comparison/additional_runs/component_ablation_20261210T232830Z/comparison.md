# HAM10000 DINOv3-Base component ablation

Five seeds; original validation-accuracy checkpoint selection. ScopeMix result reused from the original run.

| Method | Status | Accuracy (%) | Balanced accuracy (%) | Macro F1 (%) | Macro AUROC (%) |
| --- | --- | --- | --- | --- | --- |
| DWConv only | complete | 85.97 ± 0.92 | 84.28 ± 0.54 | 79.85 ± 1.69 | 98.12 ± 0.16 |
| DWConv + GroupNorm | complete | 86.47 ± 0.41 | 84.06 ± 0.81 | 79.13 ± 0.44 | 98.06 ± 0.13 |
| DWConv + PWConv (G=8) | complete | 92.61 ± 0.21 | 86.81 ± 0.70 | 87.82 ± 0.45 | 98.11 ± 0.45 |
| ScopeMix (G=8 + GroupNorm) | complete | 92.89 ± 0.32 | 87.47 ± 1.01 | 87.70 ± 0.45 | 98.74 ± 0.27 |
