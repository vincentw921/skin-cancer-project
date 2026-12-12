import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    balanced_accuracy_score,
    classification_report,
)

from main_skin_cancer import get_datasets, CLASS_NAMES, DATASET_MEAN, DATASET_STD
from models.dinov3 import DinoV3ViTB16Classifier, DEFAULT_DW_CONFIG
from utils.config import load_run_config
from utils.metrics_log import MetricsLogger

# 2026-07-26_02-26-15_skincancer__DinoV3ViTB16Classifier (DWConv, multi-kernel+FFT+pointwise-mix)

# Default checkpoint for standalone/manual runs; overridden by passing a
# checkpoint path as the first CLI arg (e.g. from main_skin_cancer.py, which
# runs this script against its own just-finished run right after training).
_DEFAULT_CHECKPOINT_PATH = "/scr2/vincew/skin-cancer-research/runs/2026-07-26_02-26-15_skincancer__DinoV3ViTB16Classifier/best.pt"
CHECKPOINT_PATH = sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_CHECKPOINT_PATH
RUN_DIR = os.path.dirname(CHECKPOINT_PATH)
OUTPUT_DIR = os.path.join(RUN_DIR, "visualizations")

# Fallback model config, used only if config.json (written by main_skin_cancer.py's
# save_run_config) isn't found next to the checkpoint -- e.g. runs from before that
# was added.
_FALLBACK_MODEL_CONFIG = {
    "model_ckpt": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "num_classes": len(CLASS_NAMES),
    "image_size": 384,
    "dropout": 0.5,
    "use_dw": False,
    "lora_rank": 0,
}

def _detect_arch_kwargs(checkpoint_path):
    """Legacy averaging config.json files only records dw_config, not
    use_dw/lora_rank (both are toggled by commenting/uncommenting lines in
    build_model() before launching a run, so neither is ever written to
    disk) -- infer them from what's actually in the checkpoint instead."""
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["model_state_dict"]
    use_dw = any(k.startswith("adapters.") for k in state_dict)
    lora_rank = next((v.shape[0] for k, v in state_dict.items() if k.endswith(".lora_A")), 0)
    return {"use_dw": use_dw, "lora_rank": lora_rank}


_run_config = load_run_config(RUN_DIR)
if _run_config is not None and "model" in _run_config:
    MODEL_CONFIG = _run_config["model"]
    print(f"Loaded model config from {RUN_DIR}/config.json")
elif _run_config is not None and "dw_config" in _run_config:
    # Legacy averaging config.json (5-seed-avg runs): no nested
    # "model" key, just seeds/batch_size/epochs/dw_config.
    MODEL_CONFIG = {
        "model_ckpt": "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "num_classes": len(CLASS_NAMES),
        "image_size": 384,
        "dropout": 0.0,
        "dw_config": _run_config["dw_config"],
        **_detect_arch_kwargs(CHECKPOINT_PATH),
    }
    print(f"Loaded 5-seed-avg config from {RUN_DIR}/config.json; detected use_dw/lora_rank from the checkpoint")
else:
    MODEL_CONFIG = _FALLBACK_MODEL_CONFIG
    print(f"No config.json found in {RUN_DIR}; using hardcoded fallback model config (may be stale).")

MODEL_CKPT = MODEL_CONFIG["model_ckpt"]
NUM_CLASSES = MODEL_CONFIG.get("num_classes", len(CLASS_NAMES))
IMAGE_SIZE = MODEL_CONFIG["image_size"]
DROPOUT = MODEL_CONFIG["dropout"]
USE_DW = MODEL_CONFIG.get("use_dw", False)
LORA_RANK = MODEL_CONFIG.get("lora_rank", 0)

# Back-compat with config.json files predating the nested dw_config dict,
# which stored these knobs as flat keys directly under "model".
DW_CONFIG = MODEL_CONFIG.get("dw_config")
if DW_CONFIG is None:
    DW_CONFIG = {key: MODEL_CONFIG[key] for key in DEFAULT_DW_CONFIG if key in MODEL_CONFIG}

BATCH_SIZE = 16
NUM_WORKERS = 4
NUM_ATTENTION_EXAMPLES = NUM_CLASSES  # one example per class
ATTENTION_LAYOUT = (4, 3)  # number of (original | heatmap | overlay) example groups per row
ATTENTION_COMPACT_LAYOUT = (3, 3, 1)

# Must match the normalization in main_skin_cancer.get_transforms, used here to
# undo it for display.
IMAGE_MEAN = np.array(DATASET_MEAN)
IMAGE_STD = np.array(DATASET_STD)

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
        f"(val_acc={checkpoint['val_acc']:.4f})"
    )
    return model


@torch.no_grad()
def collect_predictions(model, loader, device):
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


def unnormalize(image_tensor):
    image = image_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    image = image * IMAGE_STD + IMAGE_MEAN
    return np.clip(image, 0, 1)


# ----------------------------
# 0. AUROC and other summary metrics
# ----------------------------

def compute_split_metrics(probs, labels):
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


def save_metrics_summary(path, val_metrics, test_metrics):
    """Dumps the scalar metrics (no plots, no report text) as JSON for
    programmatic aggregation across repeated runs."""
    def scalar_fields(metrics):
        return {
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_auroc": metrics["macro_auroc"],
            "per_class_auroc": {
                name: (None if np.isnan(value) else float(value))
                for name, value in zip(CLASS_NAMES, metrics["per_class_auroc"])
            },
        }

    with open(path, "w") as f:
        json.dump({"val": scalar_fields(val_metrics), "test": scalar_fields(test_metrics)}, f, indent=2)
    print(f"Saved {path}")


def log_split_metrics(metrics_logger, split_name, metrics):
    metrics_logger.log(f"\n=== {split_name} ===")
    metrics_logger.log(f"Accuracy:          {metrics['accuracy']:.4f}")
    metrics_logger.log(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    metrics_logger.log(f"Macro AUROC (one-vs-rest): {metrics['macro_auroc']:.4f}")
    metrics_logger.log("Per-class AUROC:")
    for c, name in enumerate(CLASS_NAMES):
        metrics_logger.log(f"  {name:8s} {metrics['per_class_auroc'][c]:.4f}")
    metrics_logger.log("\nClassification report:")
    metrics_logger.log(metrics["report"])


# ----------------------------
# 1. Confusion matrix (test set)
# ----------------------------

def plot_confusion_matrix(split_name, probs, labels, path):
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(labels, preds, labels=range(NUM_CLASSES))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{split_name} confusion matrix (row-normalized)")

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]:.2f}", ha="center", va="center", color=color, fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ----------------------------
# 2. ROC curves
# ----------------------------

def plot_roc_curves(split_data, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (split_name, probs, labels) in zip(axes, split_data):
        aucs = []
        for c in range(NUM_CLASSES):
            y_true = (labels == c).astype(int)
            fpr, tpr, _ = roc_curve(y_true, probs[:, c])
            class_auc = auc(fpr, tpr)
            aucs.append(class_auc)
            ax.plot(fpr, tpr, label=f"{CLASS_NAMES[c]} (AUC={class_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{split_name} ROC curves (macro AUC={np.mean(aucs):.3f})")
        ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ----------------------------
# 3. Precision-Recall curves
# ----------------------------

def plot_pr_curves(split_data, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (split_name, probs, labels) in zip(axes, split_data):
        aps = []
        for c in range(NUM_CLASSES):
            y_true = (labels == c).astype(int)
            precision, recall, _ = precision_recall_curve(y_true, probs[:, c])
            ap = average_precision_score(y_true, probs[:, c])
            aps.append(ap)
            ax.plot(recall, precision, label=f"{CLASS_NAMES[c]} (AP={ap:.3f})")

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"{split_name} Precision-Recall curves (macro AP={np.mean(aps):.3f})")
        ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ----------------------------
# 4. Predicted-probability histograms
# ----------------------------

def plot_probability_histograms(split_data, path):
    fig, axes = plt.subplots(NUM_CLASSES, 2, figsize=(12, 3 * NUM_CLASSES))
    bins = np.linspace(0, 1, 30)

    for row, class_name in enumerate(CLASS_NAMES):
        for col, (split_name, probs, labels) in enumerate(split_data):
            ax = axes[row, col]
            positive = probs[labels == row, row]
            negative = probs[labels != row, row]

            ax.hist(negative, bins=bins, alpha=0.6, density=True, color="tab:gray", label="other classes")
            ax.hist(positive, bins=bins, alpha=0.6, density=True, color="tab:blue", label=f"true {class_name}")
            ax.set_title(f"{split_name}: P({class_name})")
            ax.set_xlabel("predicted probability")
            ax.set_ylabel("density")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ----------------------------
# 5. CLS-token attention heatmaps
# ----------------------------

@torch.no_grad()
def plot_attention_maps(model, test_dataset, device, path, num_examples=NUM_ATTENTION_EXAMPLES, row_layout=ATTENTION_LAYOUT):
    # SDPA fuses the attention matmul+softmax and never materializes attention
    # weights, so switch to the eager kernel (same math, just computed
    # explicitly) purely to be able to read them off via a forward hook.
    model.backbone.config._attn_implementation = "eager"

    last_attention = model._backbone_layers()[-1].attention
    captured = {}

    def hook(module, inputs, output):
        captured["attn_weights"] = output[1]

    handle = last_attention.register_forward_hook(hook)

    df = test_dataset.dataframe
    example_indices = []
    for class_idx in range(NUM_CLASSES):
        matches = df.index[df["label"] == class_idx]
        if len(matches) > 0:
            example_indices.append(matches[0])
    example_indices = example_indices[:num_examples]

    row_layout = tuple(count for count in row_layout if count > 0)
    if not row_layout:
        raise ValueError("row_layout must contain at least one positive row size.")
    if sum(row_layout) < len(example_indices):
        raise ValueError(
            f"row_layout only has room for {sum(row_layout)} examples, "
            f"but {len(example_indices)} attention examples were selected."
        )

    patch_count = model.height * model.width

    num_examples = len(example_indices)
    row_starts = np.cumsum((0,) + row_layout[:-1])
    max_columns = max(row_layout)
    group_width = 4.0
    row_height = 2.4
    title_fontsize = 10

    # A blank spacer column between groups (rather than a subgridspec's
    # wspace) so the true/attention/pred triplet stays tight while classes
    # stay visibly separated -- constrained_layout evens out wspace
    # differences between nested gridspecs, so the old subgridspec-per-group
    # approach made within-group and between-group gaps look the same.
    cols_per_group = 3
    spacer_width_ratio = 0.35
    total_cols = max_columns * cols_per_group + (max_columns - 1)
    width_ratios = []
    for col in range(max_columns):
        width_ratios += [1, 1, 1]
        if col < max_columns - 1:
            width_ratios.append(spacer_width_ratio)

    fig = plt.figure(
        figsize=(group_width * max_columns, row_height * len(row_layout)),
        constrained_layout=True,
    )
    outer = fig.add_gridspec(len(row_layout), total_cols, width_ratios=width_ratios, wspace=0.04)
    fig.suptitle("Last-layer CLS-token attention (test set)")

    for i, idx in enumerate(example_indices):
        row = next(row_idx for row_idx, start in enumerate(row_starts) if i < start + row_layout[row_idx])
        group_col = i - row_starts[row]
        base_col = group_col * (cols_per_group + 1)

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

        image_disp = unnormalize(image)

        ax_image = fig.add_subplot(outer[row, base_col + 0])
        ax_image.imshow(image_disp)
        ax_image.set_title(f"true: {CLASS_NAMES[label]}", fontsize=title_fontsize)
        ax_image.axis("off")

        ax_attention = fig.add_subplot(outer[row, base_col + 1])
        ax_attention.imshow(cls_attn, cmap="viridis")
        ax_attention.set_title("attention", fontsize=title_fontsize)
        ax_attention.axis("off")

        ax_overlay = fig.add_subplot(outer[row, base_col + 2])
        ax_overlay.imshow(image_disp)
        ax_overlay.imshow(cls_attn, cmap="jet", alpha=0.5)
        ax_overlay.set_title(f"pred: {CLASS_NAMES[pred]} ({confidence:.2f})", fontsize=title_fontsize)
        ax_overlay.axis("off")

    handle.remove()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metrics_logger = MetricsLogger(OUTPUT_DIR)

    model = load_model(CHECKPOINT_PATH, DEVICE)

    _train_loader, val_loader, test_loader = get_datasets(
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
    )

    print("Running inference on validation set...")
    val_probs, val_labels = collect_predictions(model, val_loader, DEVICE)
    print("Running inference on test set...")
    test_probs, test_labels = collect_predictions(model, test_loader, DEVICE)

    val_metrics = compute_split_metrics(val_probs, val_labels)
    test_metrics = compute_split_metrics(test_probs, test_labels)

    log_split_metrics(metrics_logger, "Validation", val_metrics)
    log_split_metrics(metrics_logger, "Test", test_metrics)
    save_metrics_summary(os.path.join(OUTPUT_DIR, "metrics_summary.json"), val_metrics, test_metrics)

    split_data = [
        ("Validation", val_probs, val_labels),
        ("Test", test_probs, test_labels),
    ]

    plot_confusion_matrix("Test", test_probs, test_labels, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plot_roc_curves(split_data, os.path.join(OUTPUT_DIR, "roc_curves.png"))
    plot_pr_curves(split_data, os.path.join(OUTPUT_DIR, "pr_curves.png"))
    plot_probability_histograms(split_data, os.path.join(OUTPUT_DIR, "probability_histograms.png"))
    plot_attention_maps(
        model, test_loader.dataset, DEVICE,
        os.path.join(OUTPUT_DIR, "attention_maps.png"),
        row_layout=ATTENTION_LAYOUT,
    )
    plot_attention_maps(
        model, test_loader.dataset, DEVICE,
        os.path.join(OUTPUT_DIR, "attention_maps_3_3_1.png"),
        row_layout=ATTENTION_COMPACT_LAYOUT,
    )

    metrics_logger.close()
    print(f"All visualizations saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
