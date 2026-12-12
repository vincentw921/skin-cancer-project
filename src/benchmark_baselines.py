"""Plan/run a fixed-backbone multi-dataset suite, or collect its completed results."""
import argparse
import csv
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys

from main_avg import DATASETS, MEDMNIST_DATASETS, parse_args as experiment_args
from models.baseline_config import BASELINE_METHODS, resolve_baseline_config

METHODS = (*BASELINE_METHODS, "independent", "shared", "shared_modulated")
DEFAULT_DATASETS = (*[name for name in DATASETS if name != "medmnistv2"], *MEDMNIST_DATASETS)
DEFAULT_CHECKPOINT = "facebook/dinov3-vitb16-pretrain-lvd1689m"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=[*DATASETS, *MEDMNIST_DATASETS], default=DEFAULT_DATASETS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--model-ckpt", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, help="Otherwise use each dataset's default")
    parser.add_argument("--image-size", type=int, help="Otherwise use each dataset's default")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dw-design", choices=["single", "multiscale"], default="single",
                        help="Spatial-adapter design, applied only to the three sharing modes")
    parser.add_argument("--adapter-lr", type=float)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--baseline-configs", default="{}", help='JSON mapping methods to overrides, e.g. {"lka":{"bottleneck":16}}')
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="Execute the saved/new plan; default only writes a plan")
    action.add_argument("--collect", action="store_true", help="Collect existing results using the saved manifest")
    args = parser.parse_args(argv)
    if args.dw_design == "multiscale" and not (set(args.methods) - set(BASELINE_METHODS)):
        parser.error("--dw-design multiscale requires at least one spatial-adapter sharing mode")
    args.output_dir = args.output_dir.resolve()
    args.datasets = ["pathmnist" if name == "medmnistv2" else name for name in args.datasets]
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.methods)) != len(args.methods):
        parser.error("datasets and methods must be unique (medmnistv2 aliases pathmnist)")
    try:
        configs = json.loads(args.baseline_configs)
        if not isinstance(configs, dict) or configs.keys() - set(BASELINE_METHODS):
            raise ValueError("baseline-configs must map known baseline names to JSON objects")
        args.baseline_configs = {method: resolve_baseline_config(method, value) for method, value in configs.items()}
        if args.baseline_configs.keys() - set(args.methods):
            raise ValueError("baseline-configs contains methods absent from --methods")
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    return args


def make_plan(args):
    runs = []
    for dataset in args.datasets:
        for method in args.methods:
            output = args.output_dir / dataset / method
            flags = ["--method", method] if method in BASELINE_METHODS else ["--adapter-mode", method]
            command = [sys.executable, str(Path(__file__).with_name("main_avg.py").resolve()),
                       "--dataset", dataset, *flags, "--model-ckpt", args.model_ckpt,
                       "--output-dir", str(output), "--batch-size", str(args.batch_size),
                       "--seeds", *map(str, args.seeds), "--gpu-ids", *map(str, args.gpu_ids)]
            for option in ("epochs", "image_size", "adapter_lr", "head_lr", "backbone_lr"):
                value = getattr(args, option)
                if value is not None:
                    command.extend(["--" + option.replace("_", "-"), str(value)])
            if method in args.baseline_configs:
                command.extend(["--baseline-config", json.dumps(args.baseline_configs[method])])
            if method not in BASELINE_METHODS:
                command.extend(["--dw-design", args.dw_design])
            resolved = experiment_args(command[2:])  # Validate every run before starting any training.
            runs.append({"dataset": dataset, "method": method, "output_dir": str(output),
                         "model_ckpt": resolved.model_ckpt, "seeds": resolved.seeds,
                         "dw_design": args.dw_design if method not in BASELINE_METHODS else None,
                         "command": command})
    return {"schema_version": 1, "runs": runs}


def collect(output_dir, manifest):
    """Long-form table: keep metric names explicit, including multilabel metrics."""
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["dataset", "method", "status", "metric", "mean", "std", "trainable_params", "seeds", "dw_design"])
    complete = 0
    for run in manifest["runs"]:
        path = Path(run["output_dir"]) / "summary.json"
        if not path.exists():
            state = run.get("status", "missing")
            if state not in ("missing", "failed", "not_started", "incomplete", "cancelled"):
                raise ValueError(f"Manifest claims {state!r} without a summary: {path}")
            writer.writerow([run["dataset"], run["method"], state, "", "", "", "", "", run.get("dw_design")])
            continue
        if run.get("status", "complete") != "complete":
            raise ValueError(f"Manifest status contradicts saved summary: {path}")
        summary = json.loads(path.read_text())
        dataset = summary["dataset"].removeprefix("medmnistv2_")
        if (dataset != run["dataset"] or any(summary[key] != run[key] for key in ("method", "model_ckpt", "seeds"))):
            raise ValueError(f"Summary does not match planned run: {path}")
        if summary.get("dw_design") != run.get("dw_design"):
            raise ValueError(f"DW design differs from planned run: {path}")
        complete += 1
        for metric, values in summary["metrics"].items():
            writer.writerow([dataset, run["method"], "complete", metric, values["mean"], values["std"],
                             summary["trainable_params"], " ".join(map(str, summary["seeds"])), run.get("dw_design")])
    (output_dir / "results.csv").write_text(stream.getvalue())
    print(f"Collected {complete}/{len(manifest['runs'])} completed experiments into {output_dir / 'results.csv'}")


def main(argv=None):
    args = parse_args(argv)
    manifest_path = args.output_dir / "manifest.json"
    if args.collect:
        collect(args.output_dir, json.loads(manifest_path.read_text()))
        return
    if manifest_path.exists() and json.loads(manifest_path.read_text()).get("archive_only"):
        raise ValueError("This consolidated experiment is an archive; use --collect or a new output directory")
    manifest = make_plan(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Existing manifest differs; use a new output directory")
    elif any(args.output_dir.iterdir()):
        raise ValueError("New benchmark output directory must be empty")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    for run in manifest["runs"]:
        print(shlex.join(run["command"]), flush=True)
    if not args.run:
        print(f"Planned {len(manifest['runs'])} experiments. Add --run with the same options to execute.")
        return
    # Preflight all destinations before launching the first expensive run.
    for run in manifest["runs"]:
        destination = Path(run["output_dir"])
        if destination.exists() and any(destination.iterdir()):
            raise ValueError(f"Run destination is not empty: {destination}; collect results or use a new directory")
    for run in manifest["runs"]:
        subprocess.run(run["command"], check=True, cwd=Path(__file__).resolve().parent.parent)
    collect(args.output_dir, manifest)


if __name__ == "__main__":
    main()
