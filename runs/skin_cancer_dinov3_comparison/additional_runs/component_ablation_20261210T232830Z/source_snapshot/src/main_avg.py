"""Shared multi-seed classifier experiments; run with --help for dataset choices."""

import argparse
import datetime
import importlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from utils.config import save_run_config
from models.baseline_config import BASELINE_METHODS, resolve_baseline_config

REPO_ROOT = Path(__file__).resolve().parent.parent
# module, epochs, image size, DINOv3 dropout. Preserve the former runners' defaults.
DATASETS = {
    "skin_cancer": ("main_skin_cancer", 100, 384, 0.0),
    "gi": ("main_gi", 50, 384, 0.5),
    "brain": ("main_brain", 100, 384, 0.5),
    "chest": ("main_chest", 30, 512, 0.5),
    "eye_cancer": ("main_eye_cancer", 100, 384, 0.0),
    "lung_cancer": ("main_lung_cancer", 100, 384, 0.0),
    "breast_cancer": ("main_breast_cancer", 20, 224, 0.5),
    "medmnistv2": ("main_medmnistv2", 50, 224, 0.5),
}
MEDMNIST_DATASETS = (
    "pathmnist", "chestmnist", "dermamnist", "octmnist", "pneumoniamnist",
    "retinamnist", "breastmnist", "bloodmnist", "tissuemnist", "organamnist",
    "organcmnist", "organsmnist",
)
# These loaders return ImageFolder classes instead of publishing CLASS_NAMES.
FOLDER_CLASSES = {
    "gi": ["dyed-lifted-polyps", "dyed-resection-margins", "esophagitis",
           "normal-cecum", "normal-pylorus", "normal-z-line", "polyps", "ulcerative-colitis"],
    "brain": ["glioma", "meningioma", "no_tumor", "pituitary"],
    "lung_cancer": ["adenocarcinoma", "large_cell_carcinoma", "normal", "squamous_cell_carcinoma"],
}
# module, class, checkpoint, image size (DINOv3 uses dataset-specific defaults).
MODELS = {
    "dinov3": ("models.dinov3", "DinoV3ViTB16Classifier", None, None),
    "deit": ("models.deit_classifier", "DeiTClassifier", "facebook/deit-base-patch16-224", 224),
    "vit": ("models.google_vit_classifier", "GoogleViTClassifier", "google/vit-base-patch16-224", 224),
    "mae": ("models.mae_vit_classifier", "MAEViTClassifier", "timm/vit_base_patch16_224.mae", 224),
    "ibot": ("models.ibot_classifier", "IBOTClassifier", "OK-AI/ibot-vitb16-pretrain-in1k", 224),
    "swinv2": ("models.swinv2_classifier", "SwinV2Classifier", "microsoft/swinv2-base-patch4-window8-256", 256),
}
DW_CONFIG = {
    "pointwise_mix": True,
    "pointwise_mix_mode": "grouped",
    "pointwise_mix_groups": 8,
    "spatial_gating": False,
    "norm_type": "group",
    "norm_position": "post",
    "groupnorm_groups": 8,
    "channel_shuffle": False,
}
SCOPEMIX_ABLATIONS = ("late_groups4", "token_layernorm", "channel_scale", "late_kernel5",
                     "scale_init_01", "dropout_01", "dwconv_only", "dwconv_groupnorm", "dwconv_pwconv")


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return value


def positive_float(value):
    import math
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def training_fraction(value):
    value = positive_float(value)
    if value > 1:
        raise argparse.ArgumentTypeError("must be at most 1 (e.g. 0.1 for 10%)")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", "--dataset-type", required=True,
                        choices=[*DATASETS, *MEDMNIST_DATASETS],
                        help="Dataset family or a MedMNIST subset name")
    parser.add_argument("--medmnist-dataset", choices=MEDMNIST_DATASETS,
                        help="Subset for --dataset medmnistv2 (default: pathmnist)")
    parser.add_argument("--model", choices=MODELS, default="dinov3")
    parser.add_argument("--model-ckpt", help="Override the default pretrained checkpoint")
    parser.add_argument("--image-size", type=positive_int)
    parser.add_argument("--epochs", type=positive_int, help="Default depends on dataset")
    parser.add_argument("--batch-size", type=positive_int, default=16)
    parser.add_argument("--train-fraction", type=training_fraction, default=1.0,
                        help="Fraction of the existing training split; nested, stratified, matched by seed")
    parser.add_argument("--record-training-subset", action="store_true",
                        help="Also record subset indices/fingerprint at 100%% training data")
    parser.add_argument("--seeds", type=nonnegative_int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--gpu-ids", type=nonnegative_int, nargs="+", default=[0, 1, 2, 3, 4],
                        help="One CUDA device per seed, in matching order")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--adapter-mode", choices=["independent", "shared", "shared_modulated"],
                      default="independent", help="Adapter sharing strategy (default: independent)")
    mode.add_argument("--method", choices=BASELINE_METHODS,
                      help="Comparison method; ConvPass/Conv-Adapter also support DeiT, iBOT and SwinV2")
    mode.add_argument("--full-finetune", action="store_true")
    mode.add_argument("--lora-rank", type=nonnegative_int, default=0)
    parser.add_argument("--dw-design", choices=["single", "multiscale"], default="single",
                        help="single: legacy 3x3 branch; multiscale: {3,5,7} before every DINOv3 block")
    parser.add_argument("--scopemix-ablation", choices=SCOPEMIX_ABLATIONS,
                        help="One change to independent single-kernel DINOv3 ScopeMix; late = last three adapters")
    parser.add_argument("--dual-checkpoint-selection", action="store_true",
                        help="Single-label datasets: save and test checkpoints selected by validation accuracy and macro F1")
    parser.add_argument("--baseline-config", default="{}", help="JSON object overriding method defaults")
    parser.add_argument("--adapter-lr", type=positive_float,
                        help="Default: 1e-3 for baselines, 1e-2 for DW adapters")
    parser.add_argument("--head-lr", type=positive_float, default=1e-4)
    parser.add_argument("--backbone-lr", type=positive_float, default=2e-5)
    parser.add_argument("--lora-lr", type=positive_float,
                        help="LoRA learning rate (default: backbone-lr, preserving previous runs)")
    parser.add_argument("--output-dir", type=Path, help="Defaults to a timestamped folder in runs/")
    parser.add_argument("--seed", type=nonnegative_int, help=argparse.SUPPRESS)
    parser.add_argument("--gpu", type=nonnegative_int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.lora_lr is not None and not args.lora_rank:
        parser.error("--lora-lr requires --lora-rank > 0")
    if args.scopemix_ablation and (args.model != "dinov3" or args.method or args.full_finetune
                                  or args.lora_rank or args.adapter_mode != "independent"
                                  or args.dw_design != "single"):
        parser.error("--scopemix-ablation requires independent single-kernel DINOv3 DW adapters")
    if args.dw_design == "multiscale" and (args.model != "dinov3" or args.method or args.full_finetune or args.lora_rank):
        parser.error("--dw-design multiscale requires DINOv3 DW adapters (--adapter-mode)")
    try:
        overrides = json.loads(args.baseline_config)
        if not isinstance(overrides, dict):
            raise ValueError("--baseline-config must be a JSON object")
        if args.method:
            if args.model != "dinov3" and args.method != "full_finetune" and not (
                args.model in ("deit", "ibot", "swinv2") and args.method in ("convpass", "conv_adapter")
            ):
                raise ValueError("This comparison method is not supported for the selected backbone")
            args.baseline_config = resolve_baseline_config(args.method, overrides)
        elif overrides:
            raise ValueError("--baseline-config requires --method")
        else:
            args.baseline_config = {}
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    if args.method == "full_finetune":
        args.full_finetune = True
    args.adapter_lr = args.adapter_lr or (1e-3 if args.method else 1e-2)
    if args.dataset in MEDMNIST_DATASETS:
        if args.medmnist_dataset is not None and args.medmnist_dataset != args.dataset:
            parser.error("conflicting MedMNIST subset arguments")
        args.medmnist_dataset, args.dataset = args.dataset, "medmnistv2"
    if args.dataset == "medmnistv2":
        args.medmnist_dataset = args.medmnist_dataset or "pathmnist"
    elif args.medmnist_dataset is not None:
        parser.error("--medmnist-dataset requires --dataset medmnistv2")
    if args.dual_checkpoint_selection and args.dataset == "medmnistv2" and args.medmnist_dataset == "chestmnist":
        parser.error("--dual-checkpoint-selection requires a single-label dataset; ChestMNIST uses AUROC selection")
    if (args.train_fraction < 1 or args.record_training_subset) and not (
        args.dataset in ("skin_cancer", "brain") or
        (args.dataset == "medmnistv2" and args.medmnist_dataset != "chestmnist")
    ):
        parser.error("Training subsets support HAM10000, BRISC2025, and single-label MedMNIST datasets")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")
    if args.seed is None:
        if args.gpu is not None:
            parser.error("--gpu requires --seed")
        if len(args.seeds) != len(args.gpu_ids):
            parser.error("--seeds and --gpu-ids must have the same length")
    elif args.gpu is None or args.output_dir is None:
        parser.error("worker --seed requires --gpu and --output-dir")
    _, default_epochs, default_size, _ = DATASETS[args.dataset]
    args.epochs = args.epochs or default_epochs
    args.image_size = args.image_size or MODELS[args.model][3] or default_size
    skin_dino = args.dataset == "skin_cancer" and args.model == "dinov3"
    args.model_ckpt = args.model_ckpt or MODELS[args.model][2] or (
        "facebook/dinov3-vitb16-pretrain-lvd1689m" if skin_dino
        else "facebook/dinov3-vits16-pretrain-lvd1689m"
    )
    return args


def model_kwargs(args, num_classes=None):
    use_dw = not args.method and not args.full_finetune and args.lora_rank == 0
    config = {
        "model_ckpt": args.model_ckpt,
        "image_size": args.image_size,
        "use_dw": use_dw,
        "lora_rank": args.lora_rank,
        "dw_config": {**DW_CONFIG, "adapter_mode": args.adapter_mode} if use_dw else None,
    }
    if args.model == "dinov3":
        config["dropout"] = DATASETS[args.dataset][3]
        if use_dw:
            config["adapter_scale_init"] = 1e-4
            config["dw_config"]["dropout"] = 0.0
    if use_dw and args.dw_design == "multiscale":
        config["dw_config"]["kernel_sizes"] = [3, 5, 7]
        config["adapter_placement"] = "pre_block"
    if args.scopemix_ablation:
        if args.scopemix_ablation == "dwconv_only":
            config["dw_config"].update(pointwise_mix=False, norm_type="none")
        elif args.scopemix_ablation == "dwconv_groupnorm":
            config["dw_config"]["pointwise_mix"] = False
        elif args.scopemix_ablation == "dwconv_pwconv":
            config["dw_config"]["norm_type"] = "none"
        elif args.scopemix_ablation == "token_layernorm":
            config["dw_config"]["norm_type"] = "layer"
        elif args.scopemix_ablation == "channel_scale":
            config["adapter_scale_mode"] = "channel"
        elif args.scopemix_ablation == "scale_init_01":
            config["adapter_scale_init"] = 0.1
        elif args.scopemix_ablation == "dropout_01":
            config["dw_config"]["dropout"] = 0.1
        else:
            setting = {"pointwise_mix_groups": 4} if args.scopemix_ablation == "late_groups4" else {"kernel_size": 5}
            config["dw_config"]["layer_overrides"] = {str(i): dict(setting) for i in (-3, -2, -1)}
    if args.method and args.method != "full_finetune":
        config.update(method=args.method, baseline_config=args.baseline_config)
        if args.model != "dinov3":
            config["backbone_family"] = args.model
    if num_classes is not None:
        config["num_classes"] = num_classes
    return config


def classifier_spec(args):
    module_name, class_name, _, _ = MODELS[args.model]
    if args.method and args.method != "full_finetune":
        if args.model == "dinov3":
            return "models.dinov3_baselines", "DinoV3BaselineClassifier"
        return "models.spatial_baselines", "SpatialBaselineClassifier"
    return module_name, class_name


def build_model(args, num_classes, device):
    module_name, class_name = classifier_spec(args)
    classifier = getattr(importlib.import_module(module_name), class_name)
    return classifier(**model_kwargs(args, num_classes)).to(device)


def load_dataset_module(args):
    # Imports can download Kaggle data: keep them out of --help and the coordinator.
    module = importlib.import_module(DATASETS[args.dataset][0])
    if args.dataset == "medmnistv2":
        info = module.MEDMNIST_2D_INFO[args.medmnist_dataset]
        return module, info["class_names"], info["multi_label"]
    classes = FOLDER_CLASSES.get(args.dataset)
    if classes is None:
        classes = module.CLASS_NAMES
    return module, classes, False


def load_datasets(args, module, class_names):
    kwargs = {"image_size": args.image_size, "batch_size": args.batch_size}
    if args.dataset == "medmnistv2":
        kwargs["dataset_name"] = args.medmnist_dataset
    result = module.get_datasets(**kwargs)
    if args.dataset in ("gi", "brain") and list(result[3]) != list(class_names):
        raise ValueError("Dataset class order differs from the classifier labels")
    return (*result[:3], result[7] if args.dataset == "medmnistv2" else None)


def collect_predictions(model, loader, device, multi_label=False):
    import torch

    all_probs, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device, non_blocking=True)).float()
            probs = torch.sigmoid(logits) if multi_label else torch.softmax(logits, dim=1)
            if not multi_label and labels.ndim > 1:
                labels = labels.argmax(dim=1)
            all_probs.append(probs.cpu())
            all_labels.append(labels.cpu())
    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def compute_final_metrics(probs, labels, multi_label=False):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score

    num_classes = probs.shape[1]
    preds = (probs >= 0.5).astype(int) if multi_label else probs.argmax(axis=1)
    aucs, balanced_accs = [], []
    for c in range(num_classes):
        y_true = labels[:, c] if multi_label else (labels == c).astype(int)
        if len(np.unique(y_true)) < 2:
            continue
        aucs.append(roc_auc_score(y_true, probs[:, c]))
        if multi_label:
            balanced_accs.append(balanced_accuracy_score(y_true, preds[:, c]))
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, labels=None if multi_label else range(num_classes),
        average="macro", zero_division=0,
    )
    metrics = {
        "macro_auroc": float(np.mean(aucs)) if aucs else float("nan"),
        "macro_precision": float(precision), "macro_recall": float(recall), "macro_f1": float(f1),
    }
    if multi_label:
        metrics.update(
            exact_match_accuracy=float((preds == labels).all(axis=1).mean()),
            mean_label_accuracy=float((preds == labels).mean()),
            macro_balanced_accuracy=float(np.mean(balanced_accs)) if balanced_accs else float("nan"),
        )
    else:
        metrics.update(accuracy=float((preds == labels).mean()),
                       balanced_accuracy=float(balanced_accuracy_score(labels, preds)))
    return metrics


def optimizer_groups(model, args):
    groups = [
        {"params": [p for p in model.backbone.parameters() if p.requires_grad],
         "lr": args.lora_lr if args.lora_rank and args.lora_lr is not None else args.backbone_lr},
        {"params": list(model.head.parameters()), "lr": args.head_lr},
    ]
    if model.use_dw:
        groups.extend([
            {"params": list(model.adapters.parameters()), "lr": args.adapter_lr},
            {"params": [model.adapter_scales], "lr": args.head_lr},
        ])
    if hasattr(model, "baseline_adapters"):
        groups.append({"params": list(model.baseline_adapters.parameters()), "lr": args.adapter_lr})
    return [group for group in groups if group["params"]]


def validation_selection_metrics(model, loader, device):
    """One validation pass; macro F1 includes every class, even if absent."""
    from sklearn.metrics import f1_score
    probs, labels = collect_predictions(model, loader, device)
    preds = probs.argmax(axis=1)
    return {"accuracy": float((preds == labels).mean()),
            "macro_f1": float(f1_score(labels, preds, labels=range(probs.shape[1]),
                                       average="macro", zero_division=0))}


def run_seed(args):
    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    module, class_names, multi_label = load_dataset_module(args)
    model = build_model(args, len(class_names), device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    from models.adapters import adapter_parameter_counts
    adapter_counts = adapter_parameter_counts(model.adapters, model.adapter_scales) if model.use_dw else {}
    if hasattr(model, "baseline_adapters"):
        adapter_counts = {"baseline_params": sum(p.numel() for p in model.baseline_adapters.parameters())}
    if adapter_counts:
        print(f"[seed {args.seed}] {mode_tag(args)}: {adapter_counts}", flush=True)
    print(f"[seed {args.seed}] settings: model={model_kwargs(args)}; "
          f"dual_checkpoint_selection={args.dual_checkpoint_selection}", flush=True)
    optimizer = torch.optim.AdamW(optimizer_groups(model, args), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=args.epochs, T_mult=2, eta_min=1e-6,
    )
    train_loader, val_loader, test_loader, pos_weight = load_datasets(args, module, class_names)
    if args.train_fraction < 1 or args.record_training_subset:
        from utils.low_data import subset_training_loader
        train_loader, subset = subset_training_loader(
            train_loader, args.train_fraction, args.seed,
            args.output_dir / f"training_subset_seed{args.seed}.json",
        )
        print(f"[seed {args.seed}] training subset: {subset['selected_train_count']}/{subset['full_train_count']}; "
              f"indices_sha256={subset['indices_sha256']}", flush=True)
    criterion = (torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device)) if multi_label
                 else torch.nn.CrossEntropyLoss(label_smoothing=0.05))
    epoch_kwargs = {"multi_label": multi_label} if args.dataset == "medmnistv2" else {}
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    best_path = args.output_dir / f"best_seed{args.seed}.pt"
    best_val_metric = -1.0
    best_f1 = -1.0
    f1_path = args.output_dir / f"best_macro_f1_seed{args.seed}.pt"
    start_time = time.time()
    metric_name = "auroc" if multi_label else "acc"
    for epoch in range(args.epochs):
        _, train_metric = module.train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler, **epoch_kwargs,
        )
        if args.dual_checkpoint_selection:
            validation = validation_selection_metrics(model, val_loader, device)
            val_metric = validation["accuracy"]
            if not all(np.isfinite(value) for value in validation.values()):
                raise RuntimeError("Non-finite validation selection metrics")
        else:
            _, val_metric = module.validate_one_epoch(model, val_loader, criterion, device, **epoch_kwargs)
        scheduler.step()
        if val_metric > best_val_metric:
            best_val_metric = val_metric
            checkpoint = {
                "model_state_dict": model.state_dict(), "epoch": epoch + 1,
                "val_metric": val_metric, "seed": args.seed,
            }
            if not multi_label:
                checkpoint["val_acc"] = val_metric
            if args.dual_checkpoint_selection:
                checkpoint.update(selection="accuracy", validation_metrics=validation)
            torch.save(checkpoint, best_path)
        if args.dual_checkpoint_selection:
            if validation["macro_f1"] > best_f1:
                best_f1 = validation["macro_f1"]
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch + 1,
                            "seed": args.seed, "selection": "macro_f1", "val_metric": best_f1,
                            "val_acc": val_metric, "validation_metrics": validation}, f1_path)
            with (args.output_dir / f"history_seed{args.seed}.jsonl").open("a") as history:
                history.write(json.dumps({"epoch": epoch + 1, "train_accuracy": train_metric,
                                          "validation": validation, "best_accuracy": best_val_metric,
                                          "best_macro_f1": best_f1}) + "\n")
        print(
            f"[seed {args.seed} | gpu {args.gpu}] epoch {epoch + 1}/{args.epochs}  "
            f"train_{metric_name}={train_metric:.4f}  val_{metric_name}={val_metric:.4f}  "
            f"best_val_{metric_name}={best_val_metric:.4f}  elapsed={time.time() - start_time:.0f}s",
            flush=True,
        )
        if args.dual_checkpoint_selection:
            print(f"[seed {args.seed}] val_macro_f1={validation['macro_f1']:.4f}  "
                  f"best_val_macro_f1={best_f1:.4f}", flush=True)
    if best_val_metric < 0:
        raise RuntimeError("No valid validation metric; no best checkpoint was saved")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    probs, labels = collect_predictions(model, test_loader, device, multi_label)
    metrics = compute_final_metrics(probs, labels, multi_label)
    metrics.update(adapter_counts)
    metrics.update(trainable_params=trainable_params, total_params=total_params,
                   trainable_pct=trainable_params / total_params * 100, best_val_metric=best_val_metric)
    if not multi_label:
        metrics["best_val_acc"] = best_val_metric
    if args.dual_checkpoint_selection:
        metrics.update(selection="accuracy", selected_epoch=checkpoint["epoch"],
                       validation_metrics=checkpoint["validation_metrics"])
    (args.output_dir / f".metrics_seed{args.seed}.json").write_text(json.dumps(metrics))
    if args.dual_checkpoint_selection:
        print(f"[seed {args.seed}] test selection=accuracy: {json.dumps(metrics)}", flush=True)
        checkpoint = torch.load(f1_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        probs, labels = collect_predictions(model, test_loader, device, multi_label)
        f1_metrics = compute_final_metrics(probs, labels, multi_label)
        f1_metrics.update(adapter_counts)
        f1_metrics.update(trainable_params=trainable_params, total_params=total_params,
                          trainable_pct=trainable_params / total_params * 100,
                          best_val_metric=best_f1, selection="macro_f1", selected_epoch=checkpoint["epoch"],
                          validation_metrics=checkpoint["validation_metrics"])
        (args.output_dir / f".metrics_macro_f1_seed{args.seed}.json").write_text(json.dumps(f1_metrics))
        print(f"[seed {args.seed}] test selection=macro_f1: {json.dumps(f1_metrics)}", flush=True)


def write_summary(args):
    import numpy as np

    results = {s: json.loads((args.output_dir / f".metrics_seed{s}.json").read_text()) for s in args.seeds}
    multi_label = args.dataset == "medmnistv2" and args.medmnist_dataset == "chestmnist"
    keys = (["exact_match_accuracy", "mean_label_accuracy", "macro_balanced_accuracy"] if multi_label
            else ["accuracy", "balanced_accuracy"])
    keys += ["macro_auroc", "macro_precision", "macro_recall", "macro_f1"]
    first = results[args.seeds[0]]
    class_name = classifier_spec(args)[1]
    lines = [
        f"{dataset_label(args)} {len(args.seeds)}-seed average (seeds: {args.seeds})",
        f"Model: {class_name} ({args.model_ckpt})", f"Mode: {mode_tag(args)}",
        f"dw_config: {model_kwargs(args)['dw_config']}", "",
        f"Trainable parameters: {first['trainable_params']:,} / {first['total_params']:,} "
        f"({first['trainable_pct']:.4f}%)", "",
        f"Test-set metrics (mean +/- std over {len(args.seeds)} seeds):",
    ]
    if "adapter_params" in first:
        lines[6:6] = [
            f"Adapter parameters (unique, including residual scales): {first['adapter_params']:,}",
            f"  filters={first['adapter_filter_params']:,}  norms={first['adapter_norm_params']:,}  "
            f"modulation={first['adapter_modulation_params']:,}  scales={first['adapter_scale_params']:,}",
        ]
    if "baseline_params" in first:
        lines[6:6] = [f"Baseline adapter parameters: {first['baseline_params']:,}",
                      f"baseline_config: {args.baseline_config}"]
    if "adapter_params" in first:
        lines[6:6] = [f"DW design: {args.dw_design}; placement: {model_kwargs(args).get('adapter_placement', 'parallel')}"]
    for key in keys:
        values = [results[s][key] for s in args.seeds]
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        lines.append(f"  {key:24s} {np.mean(values):.4f} +/- {std:.4f}")
    lines.extend(["", "Per-seed results:"])
    best_name = "best_val_auroc" if multi_label else "best_val_acc"
    for seed, metrics in results.items():
        values = "  ".join(f"{key}={metrics[key]:.4f}" for key in keys)
        lines.append(f"  seed {seed}: {values}  {best_name}={metrics['best_val_metric']:.4f}")
    selection_results = {}
    if args.dual_checkpoint_selection:
        f1_results = {s: json.loads((args.output_dir / f".metrics_macro_f1_seed{s}.json").read_text())
                      for s in args.seeds}
        for selection, selected in (("accuracy", results), ("macro_f1", f1_results)):
            selection_results[selection] = {
                "metrics": {key: {"mean": float(np.mean([selected[s][key] for s in args.seeds])),
                                  "std": float(np.std([selected[s][key] for s in args.seeds], ddof=1))
                                  if len(args.seeds) > 1 else 0.0} for key in keys},
                "selected_epochs": {str(s): selected[s]["selected_epoch"] for s in args.seeds},
                "validation_metrics": {str(s): selected[s]["validation_metrics"] for s in args.seeds},
            }
            lines.extend(["", f"Test metrics selected by validation {selection}:"])
            for key, value in selection_results[selection]["metrics"].items():
                lines.append(f"  {key:24s} {value['mean']:.4f} +/- {value['std']:.4f}")
            lines.append(f"  selected_epochs: {selection_results[selection]['selected_epochs']}")
    summary = "\n".join(lines) + "\n"
    (args.output_dir / "summary.txt").write_text(summary)
    aggregated = {
        key: {"mean": float(np.mean([results[s][key] for s in args.seeds])),
              "std": float(np.std([results[s][key] for s in args.seeds], ddof=1)) if len(results) > 1 else 0.0}
        for key in keys
    }
    (args.output_dir / "summary.json").write_text(json.dumps({
        "dataset": dataset_label(args), "method": mode_tag(args), "model_ckpt": args.model_ckpt,
        "seeds": args.seeds, "trainable_params": first["trainable_params"],
        "total_params": first["total_params"], "metrics": aggregated,
        "dw_design": args.dw_design if model_kwargs(args)["use_dw"] else None,
        "scopemix_ablation": args.scopemix_ablation,
        "selection_results": selection_results,
        "primary_selection": "auroc" if multi_label else "accuracy",
        "train_fraction": args.train_fraction,
        "training_subsets": {
            str(seed): {k: v for k, v in json.loads(path.read_text()).items() if k != "indices"}
            for seed in args.seeds
            if (path := args.output_dir / f"training_subset_seed{seed}.json").exists()
        },
    }, indent=2))
    print(summary)
    # Keep per-seed metrics for inspection and regenerating summaries.


def dataset_label(args):
    return f"medmnistv2_{args.medmnist_dataset}" if args.dataset == "medmnistv2" else args.dataset


def mode_tag(args):
    if args.scopemix_ablation:
        return "scopemix_" + args.scopemix_ablation
    if args.method:
        return args.method
    if args.full_finetune:
        return "full_finetune"
    if args.lora_rank:
        return f"lora_rank{args.lora_rank}"
    return args.adapter_mode


def worker_command(args, seed, gpu):
    command = [sys.executable, str(Path(__file__).resolve()),
               "--dataset", args.dataset, "--model", args.model, "--model-ckpt", args.model_ckpt,
               "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
               "--image-size", str(args.image_size),
               "--adapter-lr", str(args.adapter_lr), "--head-lr", str(args.head_lr),
               "--backbone-lr", str(args.backbone_lr),
               "--train-fraction", str(args.train_fraction),
               "--seed", str(seed), "--gpu", str(gpu), "--output-dir", str(args.output_dir)]
    if args.medmnist_dataset:
        command.extend(["--medmnist-dataset", args.medmnist_dataset])
    if args.record_training_subset:
        command.append("--record-training-subset")
    if args.lora_lr is not None:
        command.extend(["--lora-lr", str(args.lora_lr)])
    if args.dual_checkpoint_selection:
        command.append("--dual-checkpoint-selection")
    if args.method:
        command.extend(["--method", args.method, "--baseline-config", json.dumps(args.baseline_config)])
    elif args.full_finetune:
        command.append("--full-finetune")
    elif args.lora_rank:
        command.extend(["--lora-rank", str(args.lora_rank)])
    else:
        command.extend(["--adapter-mode", args.adapter_mode])
        command.extend(["--dw-design", args.dw_design])
        if args.scopemix_ablation:
            command.extend(["--scopemix-ablation", args.scopemix_ablation])
    return command


def main(argv=None):
    args = parse_args(argv)
    if args.seed is not None:
        run_seed(args)
        return
    if args.output_dir is None:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        args.output_dir = REPO_ROOT / "runs" / (
            f"{stamp}_{dataset_label(args)}_{args.model}_{len(args.seeds)}seed_avg_{mode_tag(args)}"
            + ("_multiscale" if args.dw_design == "multiscale" else "")
        )
    args.output_dir = args.output_dir.resolve()
    # Avoid mixing checkpoints/metrics from separate experiments.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {args.output_dir}")
    config = vars(args).copy()
    config.pop("seed")
    config.pop("gpu")
    config["dataset_name"] = args.medmnist_dataset or args.dataset
    config["model"] = {"class": MODELS[args.model][1], **model_kwargs(args)}
    if args.method and args.method != "full_finetune":
        config["model"]["class"] = classifier_spec(args)[1]
    config["dw_config"] = config["model"]["dw_config"]
    save_run_config(args.output_dir, config)
    procs = []
    try:
        for seed, gpu in zip(args.seeds, args.gpu_ids):
            procs.append(subprocess.Popen(worker_command(args, seed, gpu)))
        failed = [p.pid for p in procs if p.wait() != 0]
        if failed:
            raise RuntimeError(f"{len(failed)} of {len(procs)} runs failed (pids {failed})")
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            proc.wait()
    write_summary(args)
    print(f"All checkpoints and summary saved to {args.output_dir}")


if __name__ == "__main__":
    main()
