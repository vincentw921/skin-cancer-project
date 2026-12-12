# Conv-Adapter, FreqFiT, LKA training queue

Queue PID: 3142667

Runs conv_adapter, freqfit, then lka sequentially. Each method runs seeds 0–4
in parallel on five distinct GPUs. Settings: DINOv3 ViT-B/16, skin cancer,
100 epochs, 384×384 inputs, batch size 16, original method defaults and learning rates.

The queue checks every 60 seconds for five GPUs with no compute processes,
under 512 MiB memory used, and under 10% utilization. gpu_assignment.json
records the selected physical devices. Logical devices 0–4 map to their UUIDs.
The queue stops if any method fails.

This queue has no dependency on the cancelled baseline or multiscale queues.
Those queues are cancelled and no multiscale follow-up is scheduled here.
The source snapshot and metadata hash match the original three methods' passed
CUDA preflight. preflight.json contains those earlier checks, with provenance in
launch.json; it is not a new training result.

Monitor:

    cat /scr2/vincew/skin-cancer-research/runs/skin_cancer_dinov3_remaining_20261113T183059Z/status.json
    tail -f /scr2/vincew/skin-cancer-research/runs/skin_cancer_dinov3_remaining_20261113T183059Z/logs/queue.log
    tail -f /scr2/vincew/skin-cancer-research/runs/skin_cancer_dinov3_remaining_20261113T183059Z/logs/training.log

Results: experiments/skin_cancer/<method>/ contains config, five best checkpoints,
seed metrics and summaries. experiments/results.csv is collected after completion
or failure. Existing completed baseline results remain in the original run directory.

Stop:

    kill -TERM 3142667
