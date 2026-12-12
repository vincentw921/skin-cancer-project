import argparse
import datetime
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, default_collate
from torchvision import transforms
from torchvision.transforms import v2

from ham10000_dataset.dataset import OneHotIdentity
from models.dinov3 import DinoV3ViTB16Classifier
from utils.config import save_run_config, optimizer_config, scheduler_config, model_config
from utils.logger import Logger

MEDMNIST_REPO_ID = "albertvillanova/medmnist-v2"

IMAGE_SIZE = 224

# Metadata for the 12 2D MedMNIST v2 datasets (the repo also ships 6 3D
# datasets -- organmnist3d, nodulemnist3d, adrenalmnist3d, fracturemnist3d,
# vesselmnist3d, synapsemnist3d -- which this script doesn't handle). Copied
# from the class_labels/n_channels/multi_label fields of the dataset's own
# (now-unusable, see load_medmnist_npz) medmnist-v2.py loading script.
MEDMNIST_2D_INFO = {
    "pathmnist": {
        "class_names": [
            "adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle",
            "normal colon mucosa", "cancer-associated stroma", "colorectal adenocarcinoma epithelium",
        ],
        "n_channels": 3,
        "multi_label": False,
    },
    "chestmnist": {
        "class_names": [
            "atelectasis", "cardiomegaly", "effusion", "infiltration", "mass", "nodule",
            "pneumonia", "pneumothorax", "consolidation", "edema", "emphysema", "fibrosis",
            "pleural", "hernia",
        ],
        "n_channels": 1,
        "multi_label": True,
    },
    "dermamnist": {
        "class_names": [
            "actinic keratoses and intraepithelial carcinoma", "basal cell carcinoma",
            "benign keratosis-like lesions", "dermatofibroma", "melanoma", "melanocytic nevi",
            "vascular lesions",
        ],
        "n_channels": 3,
        "multi_label": False,
    },
    "octmnist": {
        "class_names": ["choroidal neovascularization", "diabetic macular edema", "drusen", "normal"],
        "n_channels": 1,
        "multi_label": False,
    },
    "pneumoniamnist": {
        "class_names": ["normal", "pneumonia"],
        "n_channels": 1,
        "multi_label": False,
    },
    "retinamnist": {
        "class_names": ["0", "1", "2", "3", "4"],  # DeepDRiD 5-level DR severity grade
        "n_channels": 3,
        "multi_label": False,
    },
    "breastmnist": {
        "class_names": ["malignant", "normal, benign"],
        "n_channels": 1,
        "multi_label": False,
    },
    "bloodmnist": {
        "class_names": [
            "basophil", "eosinophil", "erythroblast", "immature granulocytes", "lymphocyte",
            "monocyte", "neutrophil", "platelet",
        ],
        "n_channels": 3,
        "multi_label": False,
    },
    "tissuemnist": {
        "class_names": [
            "collecting duct, connecting tubule", "distal convoluted tubule",
            "glomerular endothelial cells", "interstitial endothelial cells", "leukocytes",
            "podocytes", "proximal tubule segments", "thick ascending limb",
        ],
        "n_channels": 1,
        "multi_label": False,
    },
    "organamnist": {
        "class_names": [
            "bladder", "femur-left", "femur-right", "heart", "kidney-left", "kidney-right",
            "liver", "lung-left", "lung-right", "pancreas", "spleen",
        ],
        "n_channels": 1,
        "multi_label": False,
    },
    "organcmnist": {
        "class_names": [
            "bladder", "femur-left", "femur-right", "heart", "kidney-left", "kidney-right",
            "liver", "lung-left", "lung-right", "pancreas", "spleen",
        ],
        "n_channels": 1,
        "multi_label": False,
    },
    "organsmnist": {
        "class_names": [
            "bladder", "femur-left", "femur-right", "heart", "kidney-left", "kidney-right",
            "liver", "lung-left", "lung-right", "pancreas", "spleen",
        ],
        "n_channels": 1,
        "multi_label": False,
    },
}

MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 1.0
CUTMIX_MIXUP_ONEHOT_PROBS = [0.4, 0.4, 0.2]
LABEL_SMOOTHING = 0.05
GRAD_CLIP_NORM = 1.0


def load_medmnist_npz(dataset_name):
    """Downloads (and caches) the dataset's raw .npz from the HF hub and loads it.

    `datasets.load_dataset` can't be used here: this repo ships a legacy
    GeneratorBasedBuilder loading script, and datasets>=5.0 (installed here)
    dropped script-based dataset loading entirely. The npz already has the
    train/val/test image and label arrays directly, so we load it with numpy
    instead -- this replicates exactly what that script's _generate_examples
    does.
    """
    path = hf_hub_download(repo_id=MEDMNIST_REPO_ID, filename=f"data/{dataset_name}.npz", repo_type="dataset")
    return np.load(path)


def compute_dataset_stats(images, n_channels):
    """Per-channel mean/std (over [0,1]-scaled pixels) of the train split, computed
    directly from the already-in-memory npz array. MedMNIST v2 spans 12 very
    different imaging modalities (histology, X-ray, OCT, ultrasound, ...), so unlike
    the single-dataset main_*.py scripts there's no one fixed constant that fits all
    of them. Grayscale datasets get a single-channel stat replicated to 3 channels,
    since every image is RGB-widened before the model sees it.
    """
    arr = images.astype(np.float64) / 255.0
    if n_channels == 1:
        mean, std = float(arr.mean()), float(arr.std())
        return [mean, mean, mean], [std, std, std]
    mean = arr.mean(axis=(0, 1, 2))
    std = arr.std(axis=(0, 1, 2))
    return mean.tolist(), std.tolist()


class MedMNISTDataset(Dataset):
    def __init__(self, images, labels, transform, multi_label):
        self.images = images  # uint8, (N, 28, 28) or (N, 28, 28, 3)
        self.labels = labels  # uint8, (N, 1) class index or (N, num_classes) multi-hot
        self.transform = transform
        self.multi_label = multi_label

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index]).convert("RGB")
        image = self.transform(image)

        if self.multi_label:
            label = torch.from_numpy(self.labels[index].astype(np.float32))
        else:
            label = int(self.labels[index, 0])

        return image, label


def get_transforms(image_size, mean, std):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop((image_size, image_size), scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandAugment(num_ops=2, magnitude=7),
        transforms.ColorJitter(brightness=0.2, contrast=0.02, saturation=0.02, hue=0.001),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.5, scale=(0.05, 0.10), ratio=(0.5, 2.0)),
        transforms.Normalize(mean=mean, std=std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_transform, eval_transform


def make_collate_fns(num_classes):
    # Single-label path: int class indices -> cutmix/mixup/one-hot, same as
    # main_skin_cancer.py / main_brain.py.
    cutmix_or_mixup = v2.RandomChoice([
        v2.CutMix(num_classes=num_classes, alpha=CUTMIX_ALPHA),
        v2.MixUp(num_classes=num_classes, alpha=MIXUP_ALPHA),
        OneHotIdentity(num_classes=num_classes),
    ], p=CUTMIX_MIXUP_ONEHOT_PROBS)

    onehot = OneHotIdentity(num_classes=num_classes)

    def train_collate_fn(batch):
        return cutmix_or_mixup(*default_collate(batch))

    def eval_collate_fn(batch):
        return onehot(*default_collate(batch))

    return train_collate_fn, eval_collate_fn


class LabelIdentity(torch.nn.Module):
    # Multi-label targets are already a multi-hot float vector (not a class index), so
    # unlike OneHotIdentity there's no one-hot encoding to do here.
    def forward(self, images, labels):
        return images, labels


def smooth_labels(labels, smoothing):
    # Symmetric smoothing for multi-label BCE targets: pulls both 0s and 1s toward 0.5,
    # since BCEWithLogitsLoss has no built-in label_smoothing like CrossEntropyLoss does.
    return labels * (1.0 - smoothing) + 0.5 * smoothing


def make_multilabel_collate_fn(num_classes):
    cutmix_or_mixup = v2.RandomChoice([
        v2.CutMix(num_classes=num_classes, alpha=CUTMIX_ALPHA),
        v2.MixUp(num_classes=num_classes, alpha=MIXUP_ALPHA),
        LabelIdentity(),
    ], p=CUTMIX_MIXUP_ONEHOT_PROBS)

    def train_collate_fn(batch):
        images, labels = default_collate(batch)
        labels = smooth_labels(labels, LABEL_SMOOTHING)
        return cutmix_or_mixup(images, labels)

    return train_collate_fn


def get_datasets(dataset_name, image_size, batch_size, num_workers=4):
    info = MEDMNIST_2D_INFO[dataset_name]
    multi_label = info["multi_label"]
    class_names = info["class_names"]
    num_classes = len(class_names)

    npz = load_medmnist_npz(dataset_name)
    train_images, train_labels = npz["train_images"], npz["train_labels"]
    val_images, val_labels = npz["val_images"], npz["val_labels"]
    test_images, test_labels = npz["test_images"], npz["test_labels"]

    dataset_mean, dataset_std = compute_dataset_stats(train_images, info["n_channels"])
    train_transform, eval_transform = get_transforms(image_size, dataset_mean, dataset_std)

    train_dataset = MedMNISTDataset(train_images, train_labels, transform=train_transform, multi_label=multi_label)
    val_dataset = MedMNISTDataset(val_images, val_labels, transform=eval_transform, multi_label=multi_label)
    test_dataset = MedMNISTDataset(test_images, test_labels, transform=eval_transform, multi_label=multi_label)

    pos_weight = None
    if multi_label:
        train_collate_fn = make_multilabel_collate_fn(num_classes)

        positives = train_labels.sum(axis=0).astype(np.float64)
        negatives = len(train_labels) - positives
        pos_weight = torch.from_numpy((negatives / np.clip(positives, 1, None)).astype(np.float32))

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=train_collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    else:
        train_collate_fn, eval_collate_fn = make_collate_fns(num_classes)

        # Classes can be meaningfully imbalanced (e.g. breastmnist, pneumoniamnist),
        # so weight the sampler rather than assume balance.
        targets = train_labels[:, 0].astype(np.int64)
        class_counts = np.bincount(targets, minlength=num_classes).astype(np.float64).clip(min=1)
        sample_weights = (1.0 / class_counts)[targets]
        sampler = WeightedRandomSampler(torch.from_numpy(sample_weights), num_samples=len(targets), replacement=True)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, collate_fn=train_collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=eval_collate_fn)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=eval_collate_fn)

    return train_loader, val_loader, test_loader, num_classes, class_names, dataset_mean, dataset_std, pos_weight


def grad_norm(module):
    total = 0
    for p in module.parameters():
        if p.grad is not None:
            total += p.grad.detach().norm(2).item() ** 2
    return total ** 0.5


def _first_nonfinite(model):
    """Name of the first parameter/buffer containing a non-finite value, or None."""
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if not torch.isfinite(tensor).all():
            return name
    return None


@torch.no_grad()
def macro_auroc(logits, labels):
    """Macro-averaged per-label AUROC over a full epoch's worth of multi-label predictions."""
    probs = torch.sigmoid(logits.float()).cpu().numpy()
    labels_np = labels.cpu().numpy()
    try:
        return roc_auc_score(labels_np, probs, average="macro")
    except ValueError:
        # A label with no positives (or no negatives) in this split has an
        # undefined AUROC; fall back to only the well-defined labels.
        scores = []
        for c in range(labels_np.shape[1]):
            if len(set(labels_np[:, c])) > 1:
                scores.append(roc_auc_score(labels_np[:, c], probs[:, c]))
        return sum(scores) / len(scores) if scores else float("nan")


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, multi_label):
    model.train()

    running_loss = 0.0
    num_samples = 0
    correct = 0
    all_logits = []
    all_labels = []

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        use_amp = torch.cuda.is_available()

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            bad_param = _first_nonfinite(model)
            raise RuntimeError(
                f"Non-finite loss ({loss.item()}) at batch {batch_idx}. "
                f"logits finite: {torch.isfinite(logits).all().item()}, "
                f"images finite: {torch.isfinite(images).all().item()}, "
                f"first non-finite model tensor: {bad_param!r} "
                f"(None means all weights/buffers were still finite going into this batch, "
                f"so the NaN originated fresh in this forward pass)."
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        num_samples += batch_size

        if multi_label:
            all_logits.append(logits.detach().float().cpu())
            # labels are soft (label smoothing + cutmix/mixup), but macro_auroc needs a
            # binary indicator matrix; threshold back to hard labels for this metric only,
            # same trade-off single-label train_acc under mixup makes by argmax-ing soft labels.
            all_labels.append((labels.detach().float().cpu() >= 0.5).float())
        else:
            preds = logits.argmax(dim=1)
            targets = labels.argmax(dim=1) if labels.ndim > 1 else labels
            correct += preds.eq(targets).sum().item()

    if multi_label:
        metric = macro_auroc(torch.cat(all_logits), torch.cat(all_labels))
    else:
        metric = correct / num_samples

    return running_loss / num_samples, metric


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, multi_label):
    model.eval()

    running_loss = 0.0
    num_samples = 0
    correct = 0
    all_logits = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        num_samples += batch_size

        if multi_label:
            all_logits.append(logits.float().cpu())
            all_labels.append(labels.float().cpu())
        else:
            preds = logits.argmax(dim=1)
            targets = labels.argmax(dim=1) if labels.ndim > 1 else labels
            correct += preds.eq(targets).sum().item()

    if multi_label:
        metric = macro_auroc(torch.cat(all_logits), torch.cat(all_labels))
    else:
        metric = correct / num_samples

    return running_loss / num_samples, metric


def save_checkpoint(path, model, epoch, metric_name, metric_value):
    torch.save({
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "metric_name": metric_name,
        "metric_value": metric_value,
    }, path)


def fit(
    model,
    train_loader,
    val_loader,
    test_loader,
    optimizer,
    scheduler,
    criterion,
    device,
    epochs,
    batch_size,
    save_dir,
    multi_label,
):
    os.makedirs(save_dir, exist_ok=True)
    metric_key = "auroc" if multi_label else "acc"

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    log_file = os.path.join(save_dir, "training.log")
    logger = Logger(
        {"file": True, "trackio": True, "stdout": True, "filename": log_file},
        {"device": device.type, "model": type(model).__name__, "epochs": epochs, "grad_clip": GRAD_CLIP_NORM, "batch_size": batch_size},
    )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.write(f"Trainable parameters: {trainable_params}\n")

    history = {
        "train_loss": [],
        f"train_{metric_key}": [],
        "val_loss": [],
        f"val_{metric_key}": [],
    }

    best_val_metric = float("-inf")

    for epoch in range(epochs):
        start_time = time.time()

        train_loss, train_metric = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            multi_label=multi_label,
        )

        val_loss, val_metric = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            multi_label=multi_label,
        )

        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history[f"train_{metric_key}"].append(train_metric)
        history["val_loss"].append(val_loss)
        history[f"val_{metric_key}"].append(val_metric)

        elapsed = time.time() - start_time

        grad_norms = {
            "backbone_grad_norm": grad_norm(model.backbone),
            "head_grad_norm": grad_norm(model.head),
        }
        if model.use_dw:
            grad_norms["adapter_grad_norm"] = grad_norm(model.adapters)

        logger.write_dict({
            "epoch": epoch + 1,
            "lr": scheduler.get_lr(),
            "train_loss": train_loss,
            f"train_{metric_key}": train_metric,
            "val_loss": val_loss,
            f"val_{metric_key}": val_metric,
            "elapsed": elapsed,
            **grad_norms,
        })

        save_checkpoint(os.path.join(save_dir, "last.pt"), model, epoch + 1, f"val_{metric_key}", val_metric)

        if val_metric > best_val_metric:
            best_val_metric = val_metric
            save_checkpoint(os.path.join(save_dir, "best.pt"), model, epoch + 1, f"val_{metric_key}", val_metric)
            logger.write(f"New best val_{metric_key}: {best_val_metric:.4f} (epoch {epoch + 1}), saved to {os.path.join(save_dir, 'best.pt')}\n")

    test_loss, test_metric = validate_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        multi_label=multi_label,
    )
    logger.write(f"Test Loss: {test_loss:.4f}, Test {metric_key}: {test_metric:.4f}\n")

    return history


def main():
    parser = argparse.ArgumentParser(description="Train a DINOv3 classifier on a MedMNIST v2 2D dataset.")
    parser.add_argument(
        "--dataset", required=True, choices=sorted(MEDMNIST_2D_INFO.keys()),
        help="Which MedMNIST v2 2D dataset to train on.",
    )
    args = parser.parse_args()

    dataset_name = args.dataset
    multi_label = MEDMNIST_2D_INFO[dataset_name]["multi_label"]

    device = torch.device("cuda:5" if torch.cuda.is_available() else "cpu")

    batch_size = 16
    epochs = 50

    train_loader, val_loader, test_loader, num_classes, class_names, dataset_mean, dataset_std, pos_weight = get_datasets(
        dataset_name=dataset_name, image_size=IMAGE_SIZE, batch_size=batch_size,
    )

    dw_config = {
        "pointwise_mix": True,
        "pointwise_mix_mode": "grouped",
        "pointwise_mix_groups": 8,
        "adapter_mode": "independent",
        "spatial_gating": False,
        "norm_type": "group",
        "norm_position": "post",
        "groupnorm_groups": 8,
        "channel_shuffle": False,
    }

    model = DinoV3ViTB16Classifier(
        num_classes=num_classes,
        model_ckpt="facebook/dinov3-vits16-pretrain-lvd1689m",
        dropout=0.5,
        image_size=IMAGE_SIZE,
        use_dw=True,
        dw_config=dw_config,
    )
    model = model.to(device)

    def get_parameters():
        params = [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 2e-5},
            {"params": model.head.parameters(), "lr": 1e-4},
        ]
        if model.use_dw:
            params.extend([
                {"params": model.adapters.parameters(), "lr": 1e-2},
                {"params": model.adapter_scales, "lr": 1e-4},
            ])
        return params

    optimizer = torch.optim.AdamW(params=get_parameters(), weight_decay=1e-4)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=epochs, T_mult=2, eta_min=1e-6
    )

    if multi_label:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
        criterion_config = {
            "class": type(criterion).__name__,
            "pos_weight": dict(zip(class_names, pos_weight.tolist())),
            "label_smoothing": LABEL_SMOOTHING,
        }
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
        criterion_config = {"class": type(criterion).__name__, "label_smoothing": criterion.label_smoothing}

    save_dir = "runs/" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_medmnistv2_" + dataset_name + f"_{model.__class__.__name__}/"
    os.makedirs(save_dir, exist_ok=True)

    save_run_config(save_dir, {
        "model": model_config(model),
        "optimizer": optimizer_config(optimizer),
        "scheduler": scheduler_config(lr_scheduler),
        "criterion": criterion_config,
        "mixup_alpha": MIXUP_ALPHA,
        "cutmix_alpha": CUTMIX_ALPHA,
        "batch_size": batch_size,
        "epochs": epochs,
        "device": str(device),
        "dataset_name": dataset_name,
        "multi_label": multi_label,
        "class_names": class_names,
        "dataset_mean": dataset_mean,
        "dataset_std": dataset_std,
    })

    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=lr_scheduler,
        criterion=criterion,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        save_dir=save_dir,
        multi_label=multi_label,
    )

    print(f"Training complete. Checkpoints and config saved to {save_dir}")

    if model.use_dw:
        adapter_scales = model.adapter_scales.detach().cpu().tolist()
        print("Final adapter_scales per layer:")
        for i, scale in enumerate(adapter_scales):
            print(f"  layer {i}: {scale:.6f}")
        with open(os.path.join(save_dir, "adapter_scales.json"), "w") as f:
            json.dump({f"layer_{i}": scale for i, scale in enumerate(adapter_scales)}, f, indent=2)

    # Free the training process's GPU memory (model, optimizer state, etc.)
    # before spawning visualize_medmnistv2.py as its own process, so it has
    # room to reload the backbone and run inference on the same GPU.
    del model, optimizer, lr_scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_ckpt_path = os.path.join(save_dir, "best.pt")
    visualize_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualize_medmnistv2.py")
    print(f"Running visualize_medmnistv2.py on {best_ckpt_path}...")
    subprocess.run([sys.executable, visualize_script, best_ckpt_path], check=True)


if __name__ == "__main__":
    main()
