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

from main_lung_cancer import get_datasets, IMAGENET_MEAN, IMAGENET_STD
from models.dinov3 import DinoV3ViTB16Classifier, DEFAULT_DW_CONFIG
from utils.config import load_run_config
from utils.metrics_log import MetricsLogger

# 2026-07-22_00-11-37_lungcancer__DinoV3ViTB16Classifier
# 2026-07-22_00-25-27_lungcancer__DinoV3ViTB16Classifier
# 2026-07-22_00-36-41_lungcancer__DinoV3ViTB16Classifier

# Default checkpoint for standalone/manual runs; overridden by passing a
# checkpoint path as the first CLI arg (e.g. from main_lung_cancer.py, which
# runs this script against its own just-finished run right after training).
_DEFAULT_CHECKPOINT_PATH = "/scr2/vincew/skin-cancer-research/runs/2026-07-22_00-11-37_lungcancer__DinoV3ViTB16Classifier/best.pt"
CHECKPOINT_PATH = sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_CHECKPOINT_PATH
RUN_DIR = os.path.dirname(CHECKPOINT_PATH)
OUTPUT_DIR = os.path.join(RUN_DIR, "visualizations")

# Fallback model config, used only if config.json (written by main_lung_cancer.py's
# save_run_config) isn't found next to the checkpoint -- e.g. runs from before that
# was added.
_FALLBACK_MODEL_CONFIG = {
    "model_ckpt": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "num_classes": 4,
    "image_size": 384,
    "dropout": 0.5,
    "use_dw": False,
    "lora_rank": 0,
}

_run_config = load_run_config(RUN_DIR)
if _run_config is not None:
    MODEL_CONFIG = _run_config["model"]
    print(f"Loaded model config from {RUN_DIR}/config.json")
else:
    MODEL_CONFIG = _FALLBACK_MODEL_CONFIG
    print(f"No config.json found in {RUN_DIR}; using hardcoded fallback model config (may be stale).")

MODEL_CKPT = MODEL_CONFIG["model_ckpt"]
NUM_CLASSES = MODEL_CONFIG["num_classes"]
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
ATTENTION_COLUMNS = 2  # number of (original | heatmap | overlay) example groups per row

# Must match the normalization in main_lung_cancer.get_transforms, used here to
# undo it for display.
IMAGE_MEAN = np.array(IMAGENET_MEAN)
IMAGE_STD = np.array(IMAGENET_STD)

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

def compute_split_metrics(probs, labels, class_names):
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
            labels, preds, labels=range(NUM_CLASSES), target_names=class_names, digits=4, zero_division=0,
        ),
    }


def log_split_metrics(metrics_logger, split_name, metrics, class_names):
    metrics_logger.log(f"\n=== {split_name} ===")
    metrics_logger.log(f"Accuracy:          {metrics['accuracy']:.4f}")
    metrics_logger.log(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    metrics_logger.log(f"Macro AUROC (one-vs-rest): {metrics['macro_auroc']:.4f}")
    metrics_logger.log("Per-class AUROC:")
    for c, name in enumerate(class_names):
        metrics_logger.log(f"  {name:24s} {metrics['per_class_auroc'][c]:.4f}")
    metrics_logger.log("\nClassification report:")
    metrics_logger.log(metrics["report"])


# ----------------------------
# 1. Confusion matrices
# ----------------------------

def plot_confusion_matrices(split_data, path, class_names):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (split_name, probs, labels) in zip(axes, split_data):
        preds = probs.argmax(axis=1)
        cm = confusion_matrix(labels, preds, labels=range(NUM_CLASSES))
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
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

def plot_roc_curves(split_data, path, class_names):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (split_name, probs, labels) in zip(axes, split_data):
        aucs = []
        for c in range(NUM_CLASSES):
            y_true = (labels == c).astype(int)
            fpr, tpr, _ = roc_curve(y_true, probs[:, c])
            class_auc = auc(fpr, tpr)
            aucs.append(class_auc)
            ax.plot(fpr, tpr, label=f"{class_names[c]} (AUC={class_auc:.3f})")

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

def plot_pr_curves(split_data, path, class_names):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (split_name, probs, labels) in zip(axes, split_data):
        aps = []
        for c in range(NUM_CLASSES):
            y_true = (labels == c).astype(int)
            precision, recall, _ = precision_recall_curve(y_true, probs[:, c])
            ap = average_precision_score(y_true, probs[:, c])
            aps.append(ap)
            ax.plot(recall, precision, label=f"{class_names[c]} (AP={ap:.3f})")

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

def plot_probability_histograms(split_data, path, class_names):
    fig, axes = plt.subplots(NUM_CLASSES, 2, figsize=(12, 3 * NUM_CLASSES))
    bins = np.linspace(0, 1, 30)

    for row, class_name in enumerate(class_names):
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
def plot_attention_maps(model, test_dataset, device, path, class_names, num_examples=NUM_ATTENTION_EXAMPLES, num_columns=ATTENTION_COLUMNS):
    # SDPA fuses the attention matmul+softmax and never materializes attention
    # weights, so switch to the eager kernel (same math, just computed
    # explicitly) purely to be able to read them off via a forward hook.
    model.backbone.config._attn_implementation = "eager"

    last_attention = model._backbone_layers()[-1].attention
    captured = {}

    def hook(module, inputs, output):
        captured["attn_weights"] = output[1]

    handle = last_attention.register_forward_hook(hook)

    samples = test_dataset.samples
    example_indices = []
    for class_idx in range(NUM_CLASSES):
        idx = next((i for i, (_path, label) in enumerate(samples) if label == class_idx), None)
        if idx is not None:
            example_indices.append(idx)
    example_indices = example_indices[:num_examples]

    patch_count = model.height * model.width

    num_examples = len(example_indices)
    num_rows = -(-num_examples // num_columns)  # ceil division

    fig, axes = plt.subplots(
        num_rows, 3 * num_columns,
        figsize=(6 * num_columns, 2.6 * num_rows),
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle("Last-layer CLS-token attention (test set)")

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

        image_disp = unnormalize(image)

        axes[row, col_offset + 0].imshow(image_disp)
        axes[row, col_offset + 0].set_title(f"true: {class_names[label]}")
        axes[row, col_offset + 0].axis("off")

        axes[row, col_offset + 1].imshow(cls_attn, cmap="viridis")
        axes[row, col_offset + 1].set_title("attention")
        axes[row, col_offset + 1].axis("off")

        axes[row, col_offset + 2].imshow(image_disp)
        axes[row, col_offset + 2].imshow(cls_attn, cmap="jet", alpha=0.5)
        axes[row, col_offset + 2].set_title(f"pred: {class_names[pred]} ({confidence:.2f})")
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


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metrics_logger = MetricsLogger(OUTPUT_DIR)

    model = load_model(CHECKPOINT_PATH, DEVICE)

    _train_loader, val_loader, test_loader = get_datasets(
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
    )
    class_names = test_loader.dataset.classes

    print("Running inference on validation set...")
    val_probs, val_labels = collect_predictions(model, val_loader, DEVICE)
    print("Running inference on test set...")
    test_probs, test_labels = collect_predictions(model, test_loader, DEVICE)

    val_metrics = compute_split_metrics(val_probs, val_labels, class_names)
    test_metrics = compute_split_metrics(test_probs, test_labels, class_names)

    log_split_metrics(metrics_logger, "Validation", val_metrics, class_names)
    log_split_metrics(metrics_logger, "Test", test_metrics, class_names)

    split_data = [
        ("Validation", val_probs, val_labels),
        ("Test", test_probs, test_labels),
    ]

    plot_confusion_matrices(split_data, os.path.join(OUTPUT_DIR, "confusion_matrix.png"), class_names)
    plot_roc_curves(split_data, os.path.join(OUTPUT_DIR, "roc_curves.png"), class_names)
    plot_pr_curves(split_data, os.path.join(OUTPUT_DIR, "pr_curves.png"), class_names)
    plot_probability_histograms(split_data, os.path.join(OUTPUT_DIR, "probability_histograms.png"), class_names)
    plot_attention_maps(model, test_loader.dataset, DEVICE, os.path.join(OUTPUT_DIR, "attention_maps.png"), class_names)

    metrics_logger.close()
    print(f"All visualizations saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
