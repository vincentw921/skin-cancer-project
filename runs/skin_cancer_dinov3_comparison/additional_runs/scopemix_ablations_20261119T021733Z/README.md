# ScopeMix ablations 1–4

Four independent changes to the completed single-3×3 ScopeMix baseline:

1. Eight → four PWConv groups in the last three adapters.
2. Per-token channel LayerNorm in all adapters.
3. Per-channel alpha in all adapters, initialized to 1e-4.
4. 3×3 → 5×5 depthwise kernels in the last three adapters.

The last three adapters are indices 8–10 (transformer blocks 9–11, one-based).
All other protocol settings match the original: frozen DINOv3 ViT-B/16, skin
cancer, 100 epochs, 384×384, batch size 16, seeds 0–4, adapter LR 0.01 and
head/alpha LR 0.0001. Each method runs five seeds in parallel on five idle GPUs;
methods run sequentially. A failed method is recorded and the queue proceeds to
the next. No architectural changes are combined in this suite.

- [Live queue status](status.json) and [queue log](logs/queue.log).
- [Comparison table](comparison.md), [CSV](comparison.csv), and
  [paired differences from ScopeMix](paired_deltas.json), updated after each method.
- [Manifest](experiments/manifest.json) with exact commands, states and GPU assignments.
- [Preflight results](preflight.json): real training and validation batches for all four.
- [Tests](logs/tests.log): all 48 tests passed before launch.
- `logs/scopemix_<variant>.log`: separate training log for each method.
- `experiments/skin_cancer/scopemix_<variant>/`: configs, five checkpoints,
  seed metrics and mean/sample-SD summaries upon completion.
- `source_snapshot/src/`: frozen code used by every run; hashes and baseline
  provenance are in [launch.json](launch.json).

The baseline and AdaptFormer references are read from their saved results; neither
is retrained. Test-data metrics are reported only after best-validation-checkpoint
selection. This is an exploratory comparison, with no automatic claim of improvement.

See [implementation details and parameter budgets](../../../../docs/scopemix_ablations.md).
