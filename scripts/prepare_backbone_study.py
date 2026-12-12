"""Prepare a sequential ConvPass/Conv-Adapter queue on DeiT, SwinV2 and iBOT."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import main_avg as avg
from prepare_comparison_study import DATASETS


def make_manifest(job, datasets):
    runs = []
    for dataset in datasets:
        for family in ("deit", "swinv2", "ibot"):
            for method in ("convpass", "conv_adapter"):
                key = f"{dataset}__{family}__{method}"
                output = job / "experiments" / key
                flags = ["--dataset", dataset, "--model", family, "--method", method,
                         "--adapter-lr", ".001", "--head-lr", ".0001", "--batch-size", "16",
                         "--seeds", "0", "1", "2", "3", "4", "--gpu-ids", "0", "1", "2", "3", "4",
                         "--output-dir", str(output)]
                if dataset != "chestmnist":
                    flags.append("--dual-checkpoint-selection")
                args = avg.parse_args(flags)
                flags += ["--model-ckpt", args.model_ckpt, "--epochs", str(args.epochs), "--image-size", str(args.image_size)]
                runs.append({
                    "id": key, "dataset": dataset, "label": DATASETS.get(dataset, "HAM10000"),
                    "backbone_family": family, "method": method,
                    "display_method": "ConvPass" if method == "convpass" else "Conv-Adapter",
                    "model_ckpt": args.model_ckpt, "model_settings": avg.model_kwargs(args),
                    "train_fraction": 1., "studies": ["backbone_comparison"],
                    "epochs": args.epochs, "image_size": args.image_size, "seeds": args.seeds,
                    "selectors": ["auroc"] if dataset == "chestmnist" else ["accuracy", "macro_f1"],
                    "output_dir": str(output), "status": "not_started",
                    "command": [str(ROOT / ".venv/bin/python"), str(job / "source_snapshot/src/main_avg.py"), *flags],
                })
    return {"schema_version": 3, "runs": runs, "references": []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--predecessor", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=[*DATASETS, "skin_cancer"], default=list(DATASETS))
    args = parser.parse_args()
    if len(args.datasets) != len(set(args.datasets)):
        parser.error("Datasets must be unique")
    job = args.output_dir.resolve()
    job.mkdir(parents=True, exist_ok=False)
    (job / "logs").mkdir(); (job / "experiments").mkdir()
    shutil.copytree(ROOT / "src", job / "source_snapshot/src",
                    ignore=shutil.ignore_patterns("__pycache__", ".venv", "runs", "*.pyc"))
    shutil.copy2(ROOT / "scripts/study_queue.py", job / "training_queue.py")
    shutil.copy2(ROOT / "scripts/backbone_preflight.py", job / "preflight.py")
    manifest = make_manifest(job, args.datasets)
    (job / "experiments/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    predecessor = args.predecessor.resolve()
    config = {"repository": str(ROOT), "predecessor": str(predecessor), "required_gpus": 5,
              "environment": json.loads((predecessor / "launch.json").read_text())["environment"],
              "datasets": args.datasets, "unique_experiments": len(manifest["runs"]),
              "source_sha256": {str(p.relative_to(job / "source_snapshot/src")): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted((job / "source_snapshot/src").rglob("*.py"))}}
    (job / "launch.json").write_text(json.dumps(config, indent=2) + "\n")
    (job / "README.md").write_text(f"""# ConvPass and Conv-Adapter across backbones

{len(manifest['runs'])} experiments / {len(manifest['runs'])*5} seed runs on {len(args.datasets)} datasets:
{', '.join(DATASETS.get(d, 'HAM10000') for d in args.datasets)}.

Backbones use repository defaults: facebook/deit-base-patch16-224 (224px),
microsoft/swinv2-base-patch4-window8-256 (256px), OK-AI/ibot-vitb16-pretrain-in1k (224px).
SwinViT is interpreted as the repository's SwinV2 implementation.
Each method trains adapters and a fresh classifier head; backbone parameters are frozen.

Five seeds 0–4 in parallel on five idle GPUs; experiments run sequentially, after
[{predecessor.name}]({predecessor}/README.md). Existing queues and frozen snapshots are untouched.
Dataset epoch counts, splits, augmentation, and loss remain the runner defaults.
Batch size 16; adapter LR .001; head LR .0001; AdamW weight decay .0001;
cosine warm-restart schedule; native backbone resolutions above; head dropout 0,
matching existing non-DINO classifier defaults.

ConvPass: bottleneck 8, 3×3 spatial filter, QuickGELU, dropout .1, scale 1,
zero-initialized up projection, parallel branches around attention and MLP in every block.
Conv-Adapter: grouped spatial 3×3 down-projection, reduction 16, ReLU,
dense pointwise up-projection and learned channel scales; one branch around each MLP.
These are architecture ports of the repository's existing methods, not original-paper training reproductions.

DeiT/iBOT adapter inputs follow pre-normalization. SwinV2 preserves its native
shifted-window attention and post-normalization, with adapter branches taking raw
sublayer inputs. Spatial filters run on the full stage grid; stage-specific widths
and patch merging are retained. Swin has no prefix tokens and uses mean pooling.
ViT prefix tokens are filtered as isolated 1×1 grids, and classification uses CLS.

Single-label tasks save/test both validation-accuracy and macro-F1 checkpoints.
ChestMNIST keeps multilabel AUROC selection and explicitly named accuracy metrics.

- [status.json](status.json): current state and process ID.
- [experiments/manifest.json](experiments/manifest.json): exact commands/settings.
- [comparison.csv](comparison.csv) / [comparison.md](comparison.md): five-seed test results by dataset, backbone, method and selector.
- [preflight.json](preflight.json): real-checkpoint training/validation checks.
- [logs/queue.log](logs/queue.log): queue log; each experiment has a separate log.

Queue start requires successful preflight and matching source hashes. To cancel,
send SIGTERM to the PID in queue.pid; this also stops the current training process group.
The queue refuses accidental restarts into existing results.
""")
    print(job)


if __name__ == "__main__":
    main()
