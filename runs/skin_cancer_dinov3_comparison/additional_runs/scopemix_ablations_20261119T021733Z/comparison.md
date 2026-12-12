# ScopeMix ablation comparison

Mean ± sample SD across five seeds. Metrics are percentages. Each variant changes only one feature.

| Method | Status | Accuracy | Balanced accuracy | Macro AUROC | Macro precision | Macro recall | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScopeMix baseline | complete | 92.89 ± 0.32 | 87.47 ± 1.01 | 98.74 ± 0.27 | 88.48 ± 0.70 | 87.47 ± 1.01 | 87.70 ± 0.45 |
| AdaptFormer | complete | 93.11 ± 0.23 | 86.72 ± 0.99 | 98.33 ± 0.22 | 90.81 ± 0.47 | 86.72 ± 0.99 | 88.40 ± 0.52 |
| scopemix_late_groups4 | complete | 93.06 ± 0.30 | 87.62 ± 0.54 | 98.37 ± 0.34 | 88.79 ± 0.76 | 87.62 ± 0.54 | 87.86 ± 0.55 |
| scopemix_token_layernorm | complete | 92.50 ± 0.62 | 86.99 ± 1.28 | 98.48 ± 0.25 | 88.12 ± 1.07 | 86.99 ± 1.28 | 87.18 ± 1.19 |
| scopemix_channel_scale | complete | 92.66 ± 0.46 | 88.03 ± 0.81 | 98.81 ± 0.16 | 88.14 ± 0.64 | 88.03 ± 0.81 | 87.78 ± 0.76 |
| scopemix_late_kernel5 | complete | 92.91 ± 0.27 | 87.09 ± 1.04 | 98.68 ± 0.24 | 88.62 ± 1.34 | 87.09 ± 1.04 | 87.54 ± 1.10 |

[Paired per-seed differences](paired_deltas.json) are in percentage points relative to the original ScopeMix run.
These exploratory comparisons do not establish statistical significance or an independently confirmed improvement.
