# Skin cancer: nine DINOv3 comparisons

Detached queue PID: 2112666

Methods run sequentially: linear_probe, full_finetune, adaptformer, convpass,
mona, conv_adapter, telescopic, freqfit, lka. Each method launches seeds 0–4
in parallel on five distinct GPUs. The queue waits until five GPUs have no
compute processes, less than 512 MiB used, and less than 10% utilization.
It checks availability every 60 seconds and records its chosen physical GPUs
in gpu_assignment.json. Logical CUDA devices 0–4 map to those UUIDs in order.

Configuration: DINOv3 ViT-B/16, skin_cancer, 100 epochs, 384px, batch size 16.
All nine methods passed a real-data training/validation step before queuing.
Peak allocated memory and losses are recorded in preflight.json.

Source code is frozen under source_snapshot/src. Dataset paths reference the
original repository. launch.json records commands, thread limits, source hashes,
and the metadata hash. Cached model weights are used in offline mode.

Monitor:

    cat /scr2/vincew/skin-cancer-research/runs/skin_cancer_dinov3_9methods_20261111T192650Z/status.json
    tail -f /scr2/vincew/skin-cancer-research/runs/skin_cancer_dinov3_9methods_20261111T192650Z/logs/queue.log
    tail -f /scr2/vincew/skin-cancer-research/runs/skin_cancer_dinov3_9methods_20261111T192650Z/logs/training.log

Results: experiments/skin_cancer/<method>/ contains config, five best checkpoints,
seed metrics, summary.txt and summary.json. experiments/results.csv is collected
when the suite finishes or fails. No method starts before the prior method exits
successfully. On failure the queue stops; it does not silently skip a baseline.

Stop the queue and any training processes it launched:

    kill -TERM 2112666

To collect completed results while the suite is running:

    /scr2/vincew/skin-cancer-research/.venv/bin/python /scr2/vincew/skin-cancer-research/runs/skin_cancer_dinov3_9methods_20261111T192650Z/source_snapshot/src/benchmark_baselines.py --output-dir /scr2/vincew/skin-cancer-research/runs/skin_cancer_dinov3_9methods_20261111T192650Z/experiments --collect

## Follow-up experiment

After all nine methods succeed, the multiscale comparison runs from /scr2/vincew/skin-cancer-research/runs/skin_cancer_dinov3_multiscale_20261111T195158Z.
Its separate queue PID is 2116405; see that directory for status and stop instructions.

## Cancelled

This queue was cancelled by the user. The replacement queue is /scr2/vincew/skin-cancer-research/runs/skin_cancer_dinov3_remaining_20261113T183059Z, with only Conv-Adapter, FreqFiT, and LKA.
