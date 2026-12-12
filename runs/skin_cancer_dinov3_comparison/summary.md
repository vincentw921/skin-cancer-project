# Skin cancer — DINOv3 ViT-B/16

Mean ± sample SD across seeds 0–4; final test metrics use each seed's best validation checkpoint.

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
