"""Prepare an immutable LoRA/ConvPass comparison and four-method low-data queue.

This only prepares the job. Run its preflight.py, then training_queue.py, to launch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import main_avg as avg

BACKBONE = "facebook/dinov3-vits16-pretrain-lvd1689m"
DATASETS = {
    "retinamnist": "RetinaMNIST", "gi": "Kvasir", "pneumoniamnist": "PneumoniaMNIST",
    "brain": "BRISC2025", "bloodmnist": "BloodMNIST", "pathmnist": "PathMNIST",
    "octmnist": "OCTMNIST", "breast_cancer": "PatchCamelyon",
    "chest": "RSNA Pneumonia Detection", "chestmnist": "ChestMNIST",
}
LOW_DATA = {"skin_cancer": "HAM10000", **{k: DATASETS[k] for k in (
    "pneumoniamnist", "bloodmnist", "brain", "pathmnist")}}
METHODS = {
    "scopemix": ("ScopeMix", ["--adapter-mode", "independent", "--dw-design", "single", "--adapter-lr", ".01"]),
    "convpass": ("ConvPass", ["--method", "convpass", "--adapter-lr", ".001"]),
    "lora_rank16": ("LoRA rank 16", ["--lora-rank", "16", "--lora-lr", ".001"]),
    "full_finetune": ("Full fine-tuning", ["--full-finetune", "--backbone-lr", ".00002"]),
}


def make_manifest(job):
    runs = {}

    def add(dataset, label, method, fraction, study):
        key = f"{dataset}__{method}__p{round(100*fraction):03d}"
        if key in runs:
            runs[key]["studies"].append(study)
            return
        output = job / "experiments" / key
        selectors = ["auroc"] if dataset == "chestmnist" else ["accuracy", "macro_f1"]
        flags = ["--dataset", dataset, "--model", "dinov3", "--model-ckpt", BACKBONE,
                 *METHODS[method][1], "--head-lr", ".0001", "--batch-size", "16",
                 "--train-fraction", str(fraction), "--seeds", "0", "1", "2", "3", "4",
                 "--gpu-ids", "0", "1", "2", "3", "4", "--output-dir", str(output)]
        if selectors != ["auroc"]:
            flags.append("--dual-checkpoint-selection")
        if dataset in LOW_DATA:
            flags.append("--record-training-subset")
        args = avg.parse_args(flags)
        # Freeze defaults into the command as well as the manifest.
        flags += ["--epochs", str(args.epochs), "--image-size", str(args.image_size)]
        runs[key] = {
            "id": key, "dataset": dataset, "label": label, "display_method": METHODS[method][0],
            "method": avg.mode_tag(args), "train_fraction": fraction, "studies": [study],
            "output_dir": str(output), "model_ckpt": BACKBONE, "epochs": args.epochs,
            "image_size": args.image_size, "seeds": args.seeds, "selectors": selectors,
            "model_settings": avg.model_kwargs(args), "status": "not_started",
            "learning_rates": {"backbone": args.backbone_lr, "head": args.head_lr,
                               "adapter": args.adapter_lr, "lora": args.lora_lr},
            "command": [str(ROOT / ".venv/bin/python"), str(job / "source_snapshot/src/main_avg.py"), *flags],
        }

    for dataset, label in DATASETS.items():
        for method in ("lora_rank16", "convpass"):
            add(dataset, label, method, 1., "cross_dataset")
    for dataset, label in LOW_DATA.items():
        for fraction in (.1, .25, .5, 1.):
            for method in METHODS:
                add(dataset, label, method, fraction, "low_data")
    return {"schema_version": 3, "runs": list(runs.values()), "references": []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--predecessor", required=True, type=Path)
    parser.add_argument("--dwconv-queue", required=True, type=Path)
    args = parser.parse_args()
    job = args.output_dir.resolve()
    job.mkdir(parents=True, exist_ok=False)
    (job / "logs").mkdir()
    (job / "experiments").mkdir()
    shutil.copytree(ROOT / "src", job / "source_snapshot/src",
                    ignore=shutil.ignore_patterns("__pycache__", ".venv", "runs", "*.pyc"))
    shutil.copy2(ROOT / "scripts/study_queue.py", job / "training_queue.py")
    shutil.copy2(ROOT / "scripts/study_preflight.py", job / "preflight.py")
    manifest = make_manifest(job)
    for source in (args.dwconv_queue.resolve(), args.predecessor.resolve()):
        for run in json.loads((source / "experiments/manifest.json").read_text())["runs"]:
            manifest["references"].append({**run, "display_method": "ScopeMix",
                "studies": ["cross_dataset"], "train_fraction": 1., "status": "pending_existing_queue",
                "selectors": ["auroc"] if run["dataset"] == "chestmnist" else ["accuracy", "macro_f1"]})
    assert len(manifest["references"]) == 10
    (job / "experiments/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    predecessor_config = json.loads((args.predecessor / "launch.json").read_text())
    config = {
        "repository": str(ROOT), "predecessor": str(args.predecessor.resolve()),
        "environment": predecessor_config["environment"], "required_gpus": 5,
        "source_sha256": {str(p.relative_to(job / "source_snapshot/src")): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((job / "source_snapshot/src").rglob("*.py"))},
        "unique_experiments": len(manifest["runs"]), "new_seed_runs": len(manifest["runs"]) * 5,
        "cross_dataset_cells": 20, "low_data_cells": 80, "reused_full_data_cells": 8,
    }
    (job / "launch.json").write_text(json.dumps(config, indent=2) + "\n")
    (job / "README.md").write_text(f"""# LoRA / ConvPass cross-dataset and low-data study

Prepared for sequential background execution after [{args.predecessor.name}]({args.predecessor.resolve()}/README.md).
One experiment at a time, seeds 0–4 on five idle GPUs. Existing queues remain untouched.

- Cross-dataset: LoRA rank 16 and ConvPass on all ten datasets. Existing ScopeMix results are linked into the same comparison report.
- Low-data: HAM10000, PneumoniaMNIST, BloodMNIST, BRISC2025, PathMNIST; 10/25/50/100% training data; ScopeMix, ConvPass, LoRA rank 16, full fine-tuning.
- 92 unique new experiments / 460 seed runs. Eight identical 100% ConvPass/LoRA cells serve both tables.
- DINOv3 ViT-S/16 for every run, including HAM10000. Batch 16, existing dataset resolution and epoch count. HAM10000/BRISC2025: 100 epochs at 384; MedMNIST: 50 at 224; Kvasir: 50 at 384; RSNA: 30 at 512; PatchCamelyon: 20 at 224.
- Single-label datasets save/evaluate both validation-accuracy and macro-F1 checkpoints. ChestMNIST retains multilabel AUROC selection and separately named accuracy metrics.

## Low-data protocol

Subsample only the existing training split. For each seed, use independent per-class permutations and their prefixes at each fraction; round per-class counts to the nearest integer (at least one). Thus subsets are nested and matched across methods. Validation and test splits stay fixed. Store indices, class counts, actual fraction, and split/subset SHA256 in each seed's training_subset_seedN.json; verify paired subset hashes when generating reports.

Preserve dataset augmentation, loss, preprocessing, and full-training-split normalization statistics. This is a labelled-training-pool study using fixed preprocessing. Inverse-frequency sampler weights are recomputed within each subset. Epoch counts stay fixed, so smaller subsets receive fewer optimizer steps. No test-set tuning.

## Method settings

ScopeMix is the original independent single 3×3 DWConv + grouped 1×1 (G=8), post GroupNorm, scalar residual scale initialized to 1e-4, adapter dropout 0, no telescoping. ConvPass uses the existing implementation (bottleneck 8, adapter dropout 0.1). LoRA rank 16 adapts Q/V projections in all 12 blocks, alpha 16 / rank 16 = scale 1, frozen base, no LoRA dropout. Full fine-tuning updates the whole backbone and head.

AdamW weight decay 1e-4; head LR 1e-4 for all; ScopeMix filter LR 1e-2 and scale LR 1e-4; ConvPass/LoRA LR 1e-3; full-fine-tuning backbone LR 2e-5. LoRA LR is explicit via the new --lora-lr option (legacy default remains backbone LR). Head dropout retains dataset defaults: HAM10000 0, others 0.5. Existing cosine schedule and label smoothing remain unchanged.

## Files

- [status.json](status.json): current experiment and PID.
- [experiments/manifest.json](experiments/manifest.json): exact commands, configuration, and study membership.
- [comparison.csv](comparison.csv) / [comparison.md](comparison.md): means and sample SD across five seeds, refreshed after each run.
- [logs/queue.log](logs/queue.log): queue state; per-experiment logs alongside it.
- [preflight.json](preflight.json): real-data subset audit and GPU checks.

The queue checks frozen source hashes, requires successful preflight, waits for its predecessor, and refuses accidental restarts into existing results. To stop the queue and its current training group, send SIGTERM to the PID in queue.pid. Inspect results before planning any restart.
""")
    print(job)


if __name__ == "__main__":
    main()
