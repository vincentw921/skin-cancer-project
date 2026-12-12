import os
import datetime
import json
import random
import subprocess
import sys
import time
import zipfile

import albumentations as A
import kagglehub
import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, default_collate
from torchvision import transforms
from torchvision.transforms import v2
from PIL import Image

from ham10000_dataset.dataset import OneHotIdentity
from models.dinov3 import DinoV3ViTB16Classifier
from utils.config import save_run_config, optimizer_config, scheduler_config, model_config
from utils.logger import Logger

# RSNA Pneumonia Detection Challenge (stage 2): chest radiographs with a
# patient-level binary Target (pneumonia vs. not) plus bounding boxes for the
# opacities driving a positive Target. This repo only does classification
# (see every other main_*.py), so we train on Target alone and ignore the
# bounding-box/detection side of the competition entirely.
_DATASET_ROOT = kagglehub.competition_download("rsna-pneumonia-detection-challenge")
DATA_DIR = _DATASET_ROOT


def _ensure_extracted(root, name):
    # Kaggle serves the image sets as stage_2_*_images.zip; kagglehub may or
    # may not have already unpacked them depending on version, so handle both
    # rather than assume one layout.
    extracted_dir = os.path.join(root, name)
    zip_path = os.path.join(root, name + ".zip")
    if not os.path.isdir(extracted_dir) and os.path.isfile(zip_path):
        with zipfile.ZipFile(zip_path) as zip_file:
            zip_file.extractall(extracted_dir)
    return extracted_dir


TRAIN_IMAGES_DIR = _ensure_extracted(DATA_DIR, "stage_2_train_images")

CLASS_NAMES = ["Normal", "Pneumonia"]

# IMAGENET_MEAN = [0.485, 0.456, 0.406]
# IMAGENET_STD = [0.229, 0.224, 0.225]

# Measured per-channel over a 4,000-image random sample of the train split
# (split_metadata(), seed=42) at 224x224, after CLAHE. Channels are ~equal
# since the source DICOMs are grayscale radiographs widened to 3 channels --
# nearly identical to NIH ChestX-ray14's stats, as expected for the same
# imaging modality.
DATASET_MEAN = [0.5095, 0.5096, 0.5095]
DATASET_STD = [0.2470, 0.2469, 0.2469]

MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 1.0
CUTMIX_MIXUP_ONEHOT_PROBS = [0.4, 0.4, 0.2]
GRAD_CLIP_NORM = 1.0


def dicom_loader(path):
    dicom = pydicom.dcmread(path)
    pixel_array = dicom.pixel_array.astype(np.float32)

    # MONOCHROME1 means low pixel values are displayed as bright, the inverse
    # of the (much more common) MONOCHROME2 -- flip it so "bone/consolidation
    # is bright" holds regardless of which one a given file uses.
    if getattr(dicom, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        pixel_array = pixel_array.max() - pixel_array

    pixel_min, pixel_max = pixel_array.min(), pixel_array.max()
    if pixel_max > pixel_min:
        pixel_array = (pixel_array - pixel_min) / (pixel_max - pixel_min)
    else:
        pixel_array = np.zeros_like(pixel_array)

    pixel_array = (pixel_array * 255).astype(np.uint8)
    return Image.fromarray(pixel_array).convert("RGB")


class RSNAPneumoniaDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples  # list of (dicom_path, label)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]

        image = dicom_loader(path)
        image = self.transform(image)

        return image, label


class CLAHETransform:
    # Bridges albumentations' CLAHE into the PIL-based torchvision pipeline below; chest
    # radiographs tend to have low, non-uniform contrast, so this runs first on every split.
    def __init__(self, clip_limit=4.0, tile_grid_size=(8, 8)):
        self._clahe = A.CLAHE(clip_limit=clip_limit, tile_grid_size=tile_grid_size, p=1.0)

    def __call__(self, image):
        return Image.fromarray(self._clahe(image=np.array(image))["image"])


def get_transforms(image_size):
    clahe = CLAHETransform()

    train_transform = transforms.Compose([
        clahe,
        transforms.RandomResizedCrop((image_size, image_size), scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandAugment(num_ops=2, magnitude=7),
        transforms.ColorJitter(brightness=0.2, contrast=0.02, saturation=0.02, hue=0.001),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.5, scale=(0.05, 0.10), ratio=(0.5, 2.0)),
        transforms.Normalize(mean=DATASET_MEAN, std=DATASET_STD),
    ])

    eval_transform = transforms.Compose([
        clahe,
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=DATASET_MEAN, std=DATASET_STD),
    ])
    return train_transform, eval_transform


def make_collate_fns(num_classes):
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


def load_metadata():
    labels_df = pd.read_csv(os.path.join(DATA_DIR, "stage_2_train_labels.csv"))

    # Each patientId is one image, but a positive image can have multiple
    # bounding-box rows (one per opacity); Target is identical across a
    # patient's rows since it's an image-level label, so collapse to one row.
    metadata = labels_df.drop_duplicates(subset="patientId")[["patientId", "Target"]].copy()
    metadata["path"] = metadata["patientId"].apply(lambda pid: os.path.join(TRAIN_IMAGES_DIR, f"{pid}.dcm"))

    return metadata


def split_metadata(metadata, val_frac=0.1, test_frac=0.2, seed=42):
    # Unlike NIH ChestX-ray14, each patientId here already corresponds to a
    # single unique image (no repeat scans per patient to worry about), so a
    # plain random split is patient-disjoint by construction -- same 70/10/20
    # ratio used elsewhere in this repo for datasets without an official split
    # (see resplit_gi/resplit_brain).
    records = metadata.to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(records)

    num_samples = len(records)
    val_size = int(val_frac * num_samples)
    test_size = int(test_frac * num_samples)

    val_records = records[:val_size]
    test_records = records[val_size:val_size + test_size]
    train_records = records[val_size + test_size:]

    return train_records, val_records, test_records


def to_samples(records):
    return [(record["path"], int(record["Target"])) for record in records]


def get_datasets(image_size, batch_size, num_workers=4):
    metadata = load_metadata()
    train_records, val_records, test_records = split_metadata(metadata)

    train_transform, eval_transform = get_transforms(image_size)

    train_dataset = RSNAPneumoniaDataset(to_samples(train_records), transform=train_transform)
    val_dataset = RSNAPneumoniaDataset(to_samples(val_records), transform=eval_transform)
    test_dataset = RSNAPneumoniaDataset(to_samples(test_records), transform=eval_transform)

    num_classes = len(CLASS_NAMES)
    # ~22% of images are Target=1 (pneumonia), so weight the sampler rather
    # than assume balance, matching the other imbalanced binary/multi-class
    # datasets in this repo (eye cancer, brain, breast cancer).
    targets = torch.tensor([label for _, label in train_dataset.samples])
    class_counts = torch.bincount(targets, minlength=num_classes).float()
    sample_weights = (1.0 / class_counts)[targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_dataset), replacement=True)

    train_collate_fn, eval_collate_fn = make_collate_fns(num_classes)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, collate_fn=train_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=eval_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=eval_collate_fn)

    return train_loader, val_loader, test_loader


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


def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()

    running_loss = 0.0
    num_samples = 0
    correct = 0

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

        preds = logits.argmax(dim=1)
        targets = labels.argmax(dim=1) if labels.ndim > 1 else labels
        correct += preds.eq(targets).sum().item()

        num_samples += batch_size

    return running_loss / num_samples, correct / num_samples


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    num_samples = 0
    correct = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = images.size(0)

        running_loss += loss.item() * batch_size

        preds = logits.argmax(dim=1)
        targets = labels.argmax(dim=1) if labels.ndim > 1 else labels
        correct += preds.eq(targets).sum().item()

        num_samples += batch_size

    return running_loss / num_samples, correct / num_samples


def save_checkpoint(path, model, optimizer, scheduler, epoch, val_acc, history):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "val_acc": val_acc,
        "history": history,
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
):
    os.makedirs(save_dir, exist_ok=True)

    last_ckpt_path = os.path.join(save_dir, "last.pt")
    best_ckpt_path = os.path.join(save_dir, "best.pt")
    best_val_acc = -1.0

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
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
        )

        val_loss, val_acc = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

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
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "elapsed": elapsed,
            **grad_norms,
        })

        save_checkpoint(last_ckpt_path, model, optimizer, scheduler, epoch + 1, val_acc, history)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(best_ckpt_path, model, optimizer, scheduler, epoch + 1, val_acc, history)
            logger.write(f"New best val_acc: {best_val_acc:.4f} (epoch {epoch + 1}), saved to {best_ckpt_path}\n")

    test_loss, test_acc = validate_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )
    logger.write(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}\n")

    return history


def main():
    device = torch.device("cuda:5" if torch.cuda.is_available() else "cpu")

    batch_size = 16
    epochs = 30
    image_size = 512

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
        num_classes=len(CLASS_NAMES),
        model_ckpt="facebook/dinov3-vits16-pretrain-lvd1689m",
        dropout=0.5,
        image_size=image_size,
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
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    save_dir = "runs/" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_rsna_pneumonia_" + f"_{model.__class__.__name__}/"
    os.makedirs(save_dir, exist_ok=True)

    save_run_config(save_dir, {
        "model": model_config(model),
        "optimizer": optimizer_config(optimizer),
        "scheduler": scheduler_config(lr_scheduler),
        "criterion": {"class": type(criterion).__name__, "label_smoothing": criterion.label_smoothing},
        "mixup_alpha": MIXUP_ALPHA,
        "cutmix_alpha": CUTMIX_ALPHA,
        "batch_size": batch_size,
        "epochs": epochs,
        "device": str(device),
    })

    train_loader, val_loader, test_loader = get_datasets(image_size=image_size, batch_size=batch_size)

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
    # before spawning visualize_chest.py as its own process, so it has room
    # to reload the backbone and run inference on the same GPU.
    del model, optimizer, lr_scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_ckpt_path = os.path.join(save_dir, "best.pt")
    visualize_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualize_chest.py")
    print(f"Running visualize_chest.py on {best_ckpt_path}...")
    subprocess.run([sys.executable, visualize_script, best_ckpt_path], check=True)


if __name__ == "__main__":
    main()
