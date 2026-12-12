# AdaptFormer vs DWConv: selection, scale and dropout

Each configuration trains once per seed and evaluates two validation-selected checkpoints.
Mean ± sample SD over seeds 0–4; test metrics below are percentages.

| Configuration | Validation selection | Status | Accuracy | Balanced accuracy | Macro AUROC | Macro precision | Macro recall | Macro F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptformer | accuracy | complete | 93.04 ± 0.66 | 86.13 ± 0.86 | 98.38 ± 0.48 | 90.75 ± 1.79 | 86.13 ± 0.86 | 88.13 ± 1.19 |
| adaptformer | macro_f1 | complete | 92.85 ± 0.57 | 86.75 ± 0.69 | 98.42 ± 0.55 | 89.87 ± 2.15 | 86.75 ± 0.69 | 87.95 ± 1.30 |
| dwconv_control | accuracy | complete | 92.49 ± 0.38 | 87.30 ± 0.53 | 98.73 ± 0.24 | 87.11 ± 1.00 | 87.30 ± 0.53 | 86.87 ± 0.45 |
| dwconv_control | macro_f1 | complete | 92.79 ± 0.48 | 87.90 ± 0.83 | 98.54 ± 0.33 | 88.33 ± 0.96 | 87.90 ± 0.83 | 87.86 ± 0.71 |
| dwconv_scale_01 | accuracy | complete | 90.28 ± 3.41 | 84.69 ± 3.35 | 98.40 ± 0.73 | 84.05 ± 5.46 | 84.69 ± 3.35 | 83.97 ± 4.33 |
| dwconv_scale_01 | macro_f1 | complete | 90.17 ± 4.17 | 84.72 ± 4.29 | 98.36 ± 0.80 | 84.02 ± 5.76 | 84.72 ± 4.29 | 83.95 ± 5.18 |
| dwconv_dropout_01 | accuracy | complete | 92.39 ± 0.28 | 86.60 ± 0.67 | 98.35 ± 0.34 | 87.93 ± 1.01 | 86.60 ± 0.67 | 86.93 ± 0.61 |
| dwconv_dropout_01 | macro_f1 | complete | 92.45 ± 0.75 | 86.96 ± 0.44 | 98.40 ± 0.32 | 87.76 ± 2.02 | 86.96 ± 0.44 | 87.03 ± 0.99 |

[Paired differences](paired_deltas.json) compare the two selectors within each configuration,
and each configuration against DWConv control and AdaptFormer with the same selector.
Checkpoints use validation metrics only; ties retain the earliest epoch.
