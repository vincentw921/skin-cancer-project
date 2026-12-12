import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    multilabel_confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    balanced_accuracy_score,
    classification_report,
)

from main_medmnistv2 import get_datasets, macro_auroc, MEDMNIST_2D_INFO
from models.dinov3 import DinoV3ViTB16Classifier, DEFAULT_DW_CONFIG
from utils.config import load_run_config
from utils.metrics_log import MetricsLogger

# Default checkpoint for standalone/manual runs; overridden by passing a
# checkpoint path as the first CLI arg (e.g. from main_medmnistv2.py, which
# runs this script against its own just-finished run right after training).
_DEFAULT_CHECKPOINT_PATH = "/scr2/vincew/skin-cancer-research/runs/REPLACE_ME_medmnistv2__DinoV3ViTB16Classifier/best.pt"
CHECKPOINT_PATH = sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_CHECKPOINT_PATH
RUN_DIR = os.path.dirname(CHECKPOINT_PATH)
OUTPUT_DIR = os.path.join(RUN_DIR, "visualizations")

_run_config = load_run_config(RUN_DIR)
if _run_config is not None:
    MODEL_CONFIG = _run_config["model"]
    DATASET_NAME = _run_config.get("dataset_name")
    MULTI_LABEL = _run_config.get("multi_label")
    CLASS_NAMES = _run_config.get("class_names")
    print(f"Loaded run config from {RUN_DIR}/config.json")
else:
    MODEL_CONFIG = None
    DATASET_NAME = None
    MULTI_LABEL = None
    CLASS_NAMES = None

# Unlike the other visualize_*.py scripts' hardcoded _FALLBACK_MODEL_CONFIG, there's
# no single sensible fallback here: which of the 12 MedMNIST v2 datasets a checkpoint
# was trained on determines num_classes/multi_label/image_size, and that's only known
# from config.json. So --dataset is required whenever config.json is missing or
# predates the dataset_name/multi_label/class_names fields (e.g. runs from before
# this script existed).
if DATASET_NAME is None or MULTI_LABEL is None or CLASS_NAMES is None:
    print(f"config.json in {RUN_DIR} is missing or predates dataset metadata; --dataset is required.")
    _parser = argparse.ArgumentParser(
        description="Visualize a MedMNIST v2 checkpoint (fallback mode, used when config.json doesn't have dataset metadata)."
    )
    _parser.add_argument("--dataset", required=True, choices=sorted(MEDMNIST_2D_INFO.keys()))
    _args = _parser.parse_args(sys.argv[2:])
    DATASET_NAME = _args.dataset
    _info = MEDMNIST_2D_INFO[DATASET_NAME]
    MULTI_LABEL = _info["multi_label"]
    CLASS_NAMES = _info["class_names"]
    if MODEL_CONFIG is None:
        MODEL_CONFIG = {
            "model_ckpt": "facebook/dinov3-vits16-pretrain-lvd1689m",
            "num_classes": len(CLASS_NAMES),
            "image_size": 224,
            "dropout": 0.0,
            "use_dw": True,
            "lora_rank": 0,
        }

NUM_CLASSES = len(CLASS_NAMES)

MODEL_CKPT = MODEL_CONFIG["model_ckpt"]
IMAGE_SIZE = MODEL_CONFIG["image_size"]
DROPOUT = MODEL_CONFIG.get("dropout", 0.0)
USE_DW = MODEL_CONFIG.get("use_dw", False)
LORA_RANK = MODEL_CONFIG.get("lora_rank", 0)

# Back-compat with config.json files predating the nested dw_config dict,
# which stored these knobs as flat keys directly under "model".
DW_CONFIG = MODEL_CONFIG.get("dw_config")
if DW_CONFIG is None:
    DW_CONFIG = {key: MODEL_CONFIG[key] for key in DEFAULT_DW_CONFIG if key in MODEL_CONFIG}

BATCH_SIZE = 64
NUM_WORKERS = 8

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path, device):
    model = DinoV3ViTB16Classifier(
        num_classes=NUM_CLASSES,
        model_ckpt=MODEL_CKPT,
        dropout=DROPOUT,
        image_size=IMAGE_SIZE,
        use_dw=USE_DW,
        dw_config=DW_CONFIG,
        lora_rank=LORA_RANK,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print(
        f"Loaded checkpoint from epoch {checkpoint['epoch']} "
        f"({checkpoint['metric_name']}={checkpoint['metric_value']:.4f})"
    )
    return model


def unnormalize(image_tensor, mean, std):
    image = image_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    image = image * np.array(std) + np.array(mean)
    return np.clip(image, 0, 1)


# ============================================================
# Single-label path (11 of the 12 2D datasets)
# ============================================================

@torch.no_grad()
def sl_collect_predictions(model, loader, device):
    all_probs = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits.float(), dim=1).cpu()

        if labels.ndim > 1:
            labels = labels.argmax(dim=1)

        all_probs.append(probs)
        all_labels.append(labels)

    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def sl_compute_split_metrics(probs, labels):
    """Accuracy, balanced accuracy, per-class + macro one-vs-rest AUROC, and a
    full precision/recall/F1 classification report for one split's predictions."""
    preds = probs.argmax(axis=1)

    aucs = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        y_true = (labels == c).astype(int)
        if len(np.unique(y_true)) < 2:
            continue  # class absent from this split; leave as NaN
        aucs[c] = roc_auc_score(y_true, probs[:, c])

    return {
        "accuracy": float((preds == labels).mean()),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "per_class_auroc": aucs,
        "macro_auroc": float(np.nanmean(aucs)),
        "report": classification_report(
            labels, preds, labels=range(NUM_CLASSES), target_names=CLASS_NAMES, digits=4, zero_division=0,
        ),
    }


def sl_log_split_metrics(metrics_logger, split_name, metrics):
    metrics_logger.log(f"\n=== {split_name} ===")
    metrics_logger.log(f"Accuracy:          {metrics['accuracy']:.4f}")
    metrics_logger.log(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    metrics_logger.log(f"Macro AUROC (one-vs-rest): {metrics['macro_auroc']:.4f}")
    metrics_logger.log("Per-class AUROC:")
    for c, name in enumerate(CLASS_NAMES):
        metrics_logger.log(f"  {name:40s} {metrics['per_class_auroc'][c]:.4f}")
    metrics_logger.log("\nClassification report:")
    metrics_logger.log(metrics["report"])


def sl_plot_confusion_matrices(split_data, path):
    fig, axes = plt.subplots(1, 2, figsize=(max(10, NUM_CLASSES), max(6, NUM_CLASSES * 0.5)))

    for ax, (split_name, probs, labels) in zip(axes, split_data):
        preds = probs.argmax(axis=1)
        cm = confusion_matrix(labels, preds, labels=range(NUM_CLASSES))
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(CLASS_NAMES, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{split_name} confusion matrix (row-normalized)")

        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]:.2f}", ha="center", va="center", color=color, fontsize=7)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def sl_plot_roc_curves(split_data, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (split_name, probs, labels) in zip(axes, split_data):
        aucs = []
        for c in range(NUM_CLASSES):
            y_true = (labels == c).astype(int)
            if len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, probs[:, c])
            class_auc = auc(fpr, tpr)
            aucs.append(class_auc)
            ax.plot(fpr, tpr, label=f"{CLASS_NAMES[c]} (AUC={class_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{split_name} ROC curves (macro AUC={np.mean(aucs):.3f})")
        ax.legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def sl_plot_pr_curves(split_data, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (split_name, probs, labels) in zip(axes, split_data):
        aps = []
        for c in range(NUM_CLASSES):
            y_true = (labels == c).astype(int)
            if len(np.unique(y_true)) < 2:
                continue
            precision, recall, _ = precision_recall_curve(y_true, probs[:, c])
            ap = average_precision_score(y_true, probs[:, c])
            aps.append(ap)
            ax.plot(recall, precision, label=f"{CLASS_NAMES[c]} (AP={ap:.3f})")

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"{split_name} Precision-Recall curves (macro AP={np.mean(aps):.3f})")
        ax.legend(fontsize=7, loc="lower left")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def sl_plot_probability_histograms(split_data, path):
    fig, axes = plt.subplots(NUM_CLASSES, 2, figsize=(12, 2.5 * NUM_CLASSES), constrained_layout=True)
    bins = np.linspace(0, 1, 30)

    for row, class_name in enumerate(CLASS_NAMES):
        for col, (split_name, probs, labels) in enumerate(split_data):
            ax = axes[row, col]
            positive = probs[labels == row, row]
            negative = probs[labels != row, row]

            ax.hist(negative, bins=bins, alpha=0.6, density=True, color="tab:gray", label="other classes")
            ax.hist(positive, bins=bins, alpha=0.6, density=True, color="tab:blue", label=f"true {class_name}")
            ax.set_title(f"{split_name}: P({class_name})", fontsize=9)
            ax.set_xlabel("predicted probability")
            ax.set_ylabel("density")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


@torch.no_grad()
def sl_plot_attention_maps(model, test_dataset, device, path, dataset_mean, dataset_std, num_columns=2):
    # SDPA fuses the attention matmul+softmax and never materializes attention
    # weights, so switch to the eager kernel (same math, just computed
    # explicitly) purely to be able to read them off via a forward hook.
    model.backbone.config._attn_implementation = "eager"

    last_attention = model._backbone_layers()[-1].attention
    captured = {}

    def hook(module, inputs, output):
        captured["attn_weights"] = output[1]

    handle = last_attention.register_forward_hook(hook)

    labels_arr = test_dataset.labels[:, 0]
    example_indices = []
    for class_idx in range(NUM_CLASSES):
        idx = next((i for i, label in enumerate(labels_arr) if label == class_idx), None)
        if idx is not None:
            example_indices.append(idx)

    patch_count = model.height * model.width

    num_examples = len(example_indices)
    num_rows = -(-num_examples // num_columns)  # ceil division

    fig, axes = plt.subplots(
        num_rows, 3 * num_columns,
        figsize=(6.5 * num_columns, 2.6 * num_rows),
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle(f"Last-layer CLS-token attention (test set, {DATASET_NAME})")

    for i, idx in enumerate(example_indices):
        row = i // num_columns
        col_offset = (i % num_columns) * 3

        image, label = test_dataset[idx]
        image_batch = image.unsqueeze(0).to(device)

        logits = model(image_batch)
        probs = torch.softmax(logits.float(), dim=1)[0].cpu()
        pred = probs.argmax().item()
        confidence = probs[pred].item()

        attn_weights = captured["attn_weights"]  # (1, heads, seq_len, seq_len)
        num_prefix = attn_weights.shape[-1] - patch_count
        cls_attn = attn_weights[0, :, 0, num_prefix:].mean(dim=0)  # (patch_count,), averaged over heads
        cls_attn = cls_attn.reshape(1, 1, model.height, model.width)
        cls_attn = F.interpolate(cls_attn, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        cls_attn = cls_attn[0, 0].cpu().numpy()
        cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)

        image_disp = unnormalize(image, dataset_mean, dataset_std)

        axes[row, col_offset + 0].imshow(image_disp)
        axes[row, col_offset + 0].set_title(f"true: {CLASS_NAMES[label]}", fontsize=9)
        axes[row, col_offset + 0].axis("off")

        axes[row, col_offset + 1].imshow(cls_attn, cmap="viridis")
        axes[row, col_offset + 1].set_title("attention")
        axes[row, col_offset + 1].axis("off")

        axes[row, col_offset + 2].imshow(image_disp)
        axes[row, col_offset + 2].imshow(cls_attn, cmap="jet", alpha=0.5)
        axes[row, col_offset + 2].set_title(f"pred: {CLASS_NAMES[pred]} ({confidence:.2f})", fontsize=9)
        axes[row, col_offset + 2].axis("off")

    # Hide unused slots when num_examples isn't a multiple of num_columns.
    for i in range(num_examples, num_rows * num_columns):
        row = i // num_columns
        col_offset = (i % num_columns) * 3
        for c in range(3):
            axes[row, col_offset + c].axis("off")

    handle.remove()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def run_single_label(model, val_loader, test_loader, dataset_mean, dataset_std, metrics_logger):
    print("Running inference on validation set...")
    val_probs, val_labels = sl_collect_predictions(model, val_loader, DEVICE)
    print("Running inference on test set...")
    test_probs, test_labels = sl_collect_predictions(model, test_loader, DEVICE)

    val_metrics = sl_compute_split_metrics(val_probs, val_labels)
    test_metrics = sl_compute_split_metrics(test_probs, test_labels)

    sl_log_split_metrics(metrics_logger, "Validation", val_metrics)
    sl_log_split_metrics(metrics_logger, "Test", test_metrics)

    split_data = [
        ("Validation", val_probs, val_labels),
        ("Test", test_probs, test_labels),
    ]

    sl_plot_confusion_matrices(split_data, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    sl_plot_roc_curves(split_data, os.path.join(OUTPUT_DIR, "roc_curves.png"))
    sl_plot_pr_curves(split_data, os.path.join(OUTPUT_DIR, "pr_curves.png"))
    sl_plot_probability_histograms(split_data, os.path.join(OUTPUT_DIR, "probability_histograms.png"))
    sl_plot_attention_maps(model, test_loader.dataset, DEVICE, os.path.join(OUTPUT_DIR, "attention_maps.png"), dataset_mean, dataset_std)


# ============================================================
# Multi-label path (chestmnist only)
# ============================================================

@torch.no_grad()
def ml_collect_predictions(model, loader, device):
    all_logits = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)

        all_logits.append(logits.float().cpu())
        all_labels.append(labels.float().cpu())

    return torch.cat(all_logits), torch.cat(all_labels)


def ml_find_optimal_thresholds(probs, labels):
    """Per label, the probability threshold that maximizes Youden's J
    statistic (TPR - FPR) on the given (validation) predictions.

    An accuracy-maximizing threshold is the wrong objective for these labels:
    accuracy is dominated by the majority (negative) class whenever
    prevalence is low, so it degenerates into "always predict negative" for
    any rare finding. Youden's J instead balances sensitivity and
    specificity, the standard fix for imbalanced binary screening labels.
    """
    thresholds = np.full(NUM_CLASSES, 0.5)
    for c in range(NUM_CLASSES):
        y_true = labels[:, c].astype(int)
        if len(np.unique(y_true)) < 2:
            continue  # degenerate label in this split; keep the 0.5 default
        fpr, tpr, thresh = roc_curve(y_true, probs[:, c])
        youden_j = tpr - fpr
        thresholds[c] = np.clip(thresh[np.argmax(youden_j)], 0.0, 1.0)
    return thresholds


def ml_compute_sensitivity_specificity(probs, labels, thresholds):
    preds = (probs >= thresholds[None, :]).astype(int)
    sensitivities = np.full(NUM_CLASSES, np.nan)
    specificities = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        y_true = labels[:, c].astype(int)
        y_pred = preds[:, c]
        pos, neg = y_true == 1, y_true == 0
        if pos.any():
            sensitivities[c] = y_pred[pos].mean()
        if neg.any():
            specificities[c] = 1 - y_pred[neg].mean()
    return sensitivities, specificities


def ml_format_findings(label_vec, top_k=1):
    idx = [i for i in range(NUM_CLASSES) if label_vec[i] == 1]
    if not idx:
        return "None positive"
    names = [CLASS_NAMES[i] for i in idx]
    line = ", ".join(names[:top_k])
    if len(names) > top_k:
        line += f"\n+{len(names) - top_k} more"
    return line


def ml_format_predictions(probs_vec, threshold=0.5, top_k=1):
    idx = [i for i in range(NUM_CLASSES) if probs_vec[i] >= threshold]
    idx.sort(key=lambda i: -probs_vec[i])
    if not idx:
        top = int(np.argmax(probs_vec))
        return f"none>=0.5\n(top: {CLASS_NAMES[top]} {probs_vec[top]:.2f})"
    names = [f"{CLASS_NAMES[i]} ({probs_vec[i]:.2f})" for i in idx[:top_k]]
    line = ", ".join(names)
    if len(idx) > top_k:
        line += f"\n+{len(idx) - top_k} more"
    return line


def ml_plot_confusion_matrices(split_data, path, thresholds=None):
    if thresholds is None:
        thresholds = np.full(NUM_CLASSES, 0.5)

    fig, axes = plt.subplots(NUM_CLASSES, 2, figsize=(8, 2.5 * NUM_CLASSES), constrained_layout=True)

    for col, (split_name, probs, labels) in enumerate(split_data):
        preds = (probs >= thresholds[None, :]).astype(int)
        cms = multilabel_confusion_matrix(labels.astype(int), preds)

        for row, label_name in enumerate(CLASS_NAMES):
            ax = axes[row, col]
            cm = cms[row]
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

            ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["neg", "pos"])
            ax.set_yticklabels(["neg", "pos"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"{split_name}: {label_name} (thr={thresholds[row]:.2f})", fontsize=9)

            for i in range(2):
                for j in range(2):
                    color = "white" if cm_norm[i, j] > 0.5 else "black"
                    ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]:.2f}", ha="center", va="center", color=color, fontsize=8)

    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def ml_plot_roc_curves(split_data, path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, (split_name, probs, labels) in zip(axes, split_data):
        aucs = []
        for c in range(NUM_CLASSES):
            y_true = labels[:, c].astype(int)
            if len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, probs[:, c])
            label_auc = auc(fpr, tpr)
            aucs.append(label_auc)
            ax.plot(fpr, tpr, label=f"{CLASS_NAMES[c]} (AUC={label_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{split_name} ROC curves (macro AUC={np.mean(aucs):.3f})")
        ax.legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def ml_plot_pr_curves(split_data, path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, (split_name, probs, labels) in zip(axes, split_data):
        aps = []
        for c in range(NUM_CLASSES):
            y_true = labels[:, c].astype(int)
            if len(np.unique(y_true)) < 2:
                continue
            precision, recall, _ = precision_recall_curve(y_true, probs[:, c])
            ap = average_precision_score(y_true, probs[:, c])
            aps.append(ap)
            ax.plot(recall, precision, label=f"{CLASS_NAMES[c]} (AP={ap:.3f})")

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"{split_name} Precision-Recall curves (macro AP={np.mean(aps):.3f})")
        ax.legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def ml_plot_probability_histograms(split_data, path):
    fig, axes = plt.subplots(NUM_CLASSES, 2, figsize=(12, 2.5 * NUM_CLASSES), constrained_layout=True)
    bins = np.linspace(0, 1, 30)

    for row, label_name in enumerate(CLASS_NAMES):
        for col, (split_name, probs, labels) in enumerate(split_data):
            ax = axes[row, col]
            positive = probs[labels[:, row] == 1, row]
            negative = probs[labels[:, row] == 0, row]

            ax.hist(negative, bins=bins, alpha=0.6, density=True, color="tab:gray", label="label negative")
            ax.hist(positive, bins=bins, alpha=0.6, density=True, color="tab:red", label="label positive")
            ax.set_title(f"{split_name}: P({label_name})", fontsize=9)
            ax.set_xlabel("predicted probability")
            ax.set_ylabel("density")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


@torch.no_grad()
def ml_plot_attention_maps(model, test_dataset, device, path, dataset_mean, dataset_std, num_columns=3):
    # SDPA fuses the attention matmul+softmax and never materializes attention
    # weights, so switch to the eager kernel (same math, just computed
    # explicitly) purely to be able to read them off via a forward hook.
    model.backbone.config._attn_implementation = "eager"

    last_attention = model._backbone_layers()[-1].attention
    captured = {}

    def hook(module, inputs, output):
        captured["attn_weights"] = output[1]

    handle = last_attention.register_forward_hook(hook)

    labels_arr = test_dataset.labels  # (N, NUM_CLASSES) multi-hot
    found = {}
    for i in range(len(labels_arr)):
        for label_idx in range(NUM_CLASSES):
            if label_idx not in found and labels_arr[i, label_idx] == 1:
                found[label_idx] = i
        if len(found) == NUM_CLASSES:
            break
    example_indices = [found[i] for i in range(NUM_CLASSES) if i in found]

    patch_count = model.height * model.width

    num_examples = len(example_indices)
    num_rows = -(-num_examples // num_columns)  # ceil division

    fig, axes = plt.subplots(
        num_rows, 3 * num_columns,
        figsize=(6.5 * num_columns, 2.8 * num_rows),
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle(f"Last-layer CLS-token attention (test set, {DATASET_NAME})")

    for i, idx in enumerate(example_indices):
        row = i // num_columns
        col_offset = (i % num_columns) * 3

        image, label_vec = test_dataset[idx]
        image_batch = image.unsqueeze(0).to(device)

        logits = model(image_batch)
        probs = torch.sigmoid(logits.float())[0].cpu().numpy()

        attn_weights = captured["attn_weights"]  # (1, heads, seq_len, seq_len)
        num_prefix = attn_weights.shape[-1] - patch_count
        cls_attn = attn_weights[0, :, 0, num_prefix:].mean(dim=0)  # (patch_count,), averaged over heads
        cls_attn = cls_attn.reshape(1, 1, model.height, model.width)
        cls_attn = F.interpolate(cls_attn, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        cls_attn = cls_attn[0, 0].cpu().numpy()
        cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)

        image_disp = unnormalize(image, dataset_mean, dataset_std)

        axes[row, col_offset + 0].imshow(image_disp)
        axes[row, col_offset + 0].set_title(f"GT: {ml_format_findings(label_vec.numpy())}", fontsize=8)
        axes[row, col_offset + 0].axis("off")

        axes[row, col_offset + 1].imshow(cls_attn, cmap="viridis")
        axes[row, col_offset + 1].set_title("attention")
        axes[row, col_offset + 1].axis("off")

        axes[row, col_offset + 2].imshow(image_disp)
        axes[row, col_offset + 2].imshow(cls_attn, cmap="jet", alpha=0.5)
        axes[row, col_offset + 2].set_title(f"pred: {ml_format_predictions(probs)}", fontsize=8)
        axes[row, col_offset + 2].axis("off")

    # Hide unused slots when num_examples isn't a multiple of num_columns.
    for i in range(num_examples, num_rows * num_columns):
        row = i // num_columns
        col_offset = (i % num_columns) * 3
        for c in range(3):
            axes[row, col_offset + c].axis("off")

    handle.remove()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def run_multi_label(model, val_loader, test_loader, dataset_mean, dataset_std, metrics_logger):
    print("Running inference on validation set...")
    val_logits, val_labels = ml_collect_predictions(model, val_loader, DEVICE)
    print("Running inference on test set...")
    test_logits, test_labels = ml_collect_predictions(model, test_loader, DEVICE)

    val_probs = torch.sigmoid(val_logits).numpy()
    test_probs = torch.sigmoid(test_logits).numpy()
    val_labels_np = val_labels.numpy()
    test_labels_np = test_labels.numpy()

    val_acc = ((val_probs >= 0.5) == val_labels_np).mean()
    test_acc = ((test_probs >= 0.5) == test_labels_np).mean()
    val_auroc = macro_auroc(val_logits, val_labels)
    test_auroc = macro_auroc(test_logits, test_labels)

    metrics_logger.log(f"Validation accuracy (mean per-label @0.5): {val_acc:.4f}")
    metrics_logger.log(f"Validation AUROC (macro): {val_auroc:.4f}")
    metrics_logger.log(f"Test accuracy (mean per-label @0.5): {test_acc:.4f}")
    metrics_logger.log(f"Test AUROC (macro): {test_auroc:.4f}")

    # Per-label thresholds, tuned on validation via Youden's J then applied as-is to
    # test. Accuracy alone is reported too, but see the sensitivity/specificity
    # breakdown below -- with prevalence this low per label, an accuracy-maximizing
    # threshold degenerates into "always predict negative", so accuracy by itself is
    # not a trustworthy summary.
    tuned_thresholds = ml_find_optimal_thresholds(val_probs, val_labels_np)
    default_thresholds = np.full(NUM_CLASSES, 0.5)

    val_acc_tuned = ((val_probs >= tuned_thresholds[None, :]) == val_labels_np).mean()
    test_acc_tuned = ((test_probs >= tuned_thresholds[None, :]) == test_labels_np).mean()

    test_sens_default, test_spec_default = ml_compute_sensitivity_specificity(test_probs, test_labels_np, default_thresholds)
    test_sens_tuned, test_spec_tuned = ml_compute_sensitivity_specificity(test_probs, test_labels_np, tuned_thresholds)

    metrics_logger.log("\nPer-label thresholds tuned on validation (Youden's J: max TPR - FPR):")
    metrics_logger.log(f"  {'label':40s} {'threshold':>9s}   {'sens@0.5':>8s} {'sens@tuned':>10s}   {'spec@0.5':>8s} {'spec@tuned':>10s}")
    for c, label_name in enumerate(CLASS_NAMES):
        metrics_logger.log(
            f"  {label_name:40s} {tuned_thresholds[c]:9.3f}   "
            f"{test_sens_default[c]:8.2f} {test_sens_tuned[c]:10.2f}   "
            f"{test_spec_default[c]:8.2f} {test_spec_tuned[c]:10.2f}"
        )

    metrics_logger.log(f"\nVal accuracy       @tuned: {val_acc_tuned:.4f}")
    metrics_logger.log(f"Test accuracy      @0.5:   {test_acc:.4f}")
    metrics_logger.log(f"Test accuracy      @tuned: {test_acc_tuned:.4f}")
    metrics_logger.log(f"Test mean sensitivity @0.5:   {np.nanmean(test_sens_default):.4f}")
    metrics_logger.log(f"Test mean sensitivity @tuned: {np.nanmean(test_sens_tuned):.4f}")
    metrics_logger.log(f"Test mean specificity @0.5:   {np.nanmean(test_spec_default):.4f}")
    metrics_logger.log(f"Test mean specificity @tuned: {np.nanmean(test_spec_tuned):.4f}\n")

    split_data = [
        ("Validation", val_probs, val_labels_np),
        ("Test", test_probs, test_labels_np),
    ]

    ml_plot_confusion_matrices(split_data, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    ml_plot_confusion_matrices(
        split_data, os.path.join(OUTPUT_DIR, "confusion_matrix_tuned.png"), thresholds=tuned_thresholds,
    )
    ml_plot_roc_curves(split_data, os.path.join(OUTPUT_DIR, "roc_curves.png"))
    ml_plot_pr_curves(split_data, os.path.join(OUTPUT_DIR, "pr_curves.png"))
    ml_plot_probability_histograms(split_data, os.path.join(OUTPUT_DIR, "probability_histograms.png"))
    ml_plot_attention_maps(model, test_loader.dataset, DEVICE, os.path.join(OUTPUT_DIR, "attention_maps.png"), dataset_mean, dataset_std)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metrics_logger = MetricsLogger(OUTPUT_DIR)
    metrics_logger.log(f"Dataset: {DATASET_NAME} (multi_label={MULTI_LABEL}, {NUM_CLASSES} classes)")

    model = load_model(CHECKPOINT_PATH, DEVICE)

    _train_loader, val_loader, test_loader, _num_classes, _class_names, dataset_mean, dataset_std, _pos_weight = get_datasets(
        dataset_name=DATASET_NAME, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
    )

    if MULTI_LABEL:
        run_multi_label(model, val_loader, test_loader, dataset_mean, dataset_std, metrics_logger)
    else:
        run_single_label(model, val_loader, test_loader, dataset_mean, dataset_std, metrics_logger)

    metrics_logger.close()
    print(f"All visualizations saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
