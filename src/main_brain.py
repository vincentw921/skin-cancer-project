import os
import datetime
import json
import random
import subprocess
import sys
import time

import albumentations as A
import kagglehub
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, default_collate
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2
from PIL import Image

from ham10000_dataset.dataset import OneHotIdentity
from models.dinov3 import DinoV3ViTB16Classifier
from utils.config import save_run_config, optimizer_config, scheduler_config, model_config
from utils.logger import Logger

# BRISC2025 ships a fixed train/test split (no val) as flat per-class image
# folders under classification_task/, plus a separate segmentation_task/ we
# don't use here.
_DATASET_ROOT = kagglehub.dataset_download("briscdataset/brisc2025")
DATA_DIR = os.path.join(_DATASET_ROOT, "brisc2025", "classification_task")

# IMAGENET_MEAN = [0.485, 0.456, 0.406]
# IMAGENET_STD = [0.229, 0.224, 0.225]

# Measured per-channel over a 4,000-image random sample of the raw train/
# folder (seed=42) at 384x384. Channels are ~equal since the source JPEGs are
# grayscale T1 MRI slices widened to 3 channels.
DATASET_MEAN = [0.1738, 0.1738, 0.1738]
DATASET_STD = [0.1850, 0.1850, 0.1850]

MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 1.0
CUTMIX_MIXUP_ONEHOT_PROBS = [0.4, 0.4, 0.2]
GRAD_CLIP_NORM = 1.0


def rgb_loader(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class CLAHETransform:
    # Bridges albumentations' CLAHE into the PIL-based torchvision pipeline below; MRI
    # slices tend to have low, non-uniform contrast, so this runs first on every split.
    def __init__(self, clip_limit=4.0, tile_grid_size=(8, 8)):
        self._clahe = A.CLAHE(clip_limit=clip_limit, tile_grid_size=tile_grid_size, p=1.0)

    def __call__(self, image):
        return Image.fromarray(self._clahe(image=np.array(image))["image"])


class BrainDataset(Dataset):
    def __init__(self, samples, transform, classes=None):
        self.samples = samples  # list of (image_path, label)
        self.transform = transform
        self.classes = classes

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]

        image = rgb_loader(path)
        image = self.transform(image)

        return image, label


def resplit_brain(data_dir, val_frac=0.1, seed=42):
    # BRISC2025 ships fixed train/test folders per class but no val split. Unlike
    # NIH ChestX-ray14 there's no patient/subject id in the filenames to group by,
    # so val is carved out of train by a random image-level split instead of a
    # subject-disjoint one; the provided test split is left untouched.
    train_dataset = ImageFolder(os.path.join(data_dir, "train"))
    test_dataset = ImageFolder(os.path.join(data_dir, "test"))
    classes = train_dataset.classes

    samples = list(train_dataset.samples)
    rng = random.Random(seed)
    rng.shuffle(samples)

    val_size = int(val_frac * len(samples))
    val_samples = samples[:val_size]
    train_samples = samples[val_size:]

    return train_samples, val_samples, test_dataset.samples, classes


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


def get_datasets(image_size, batch_size, num_workers=4):
    train_samples, val_samples, test_samples, classes = resplit_brain(DATA_DIR)

    train_transform, eval_transform = get_transforms(image_size)

    train_dataset = BrainDataset(train_samples, transform=train_transform, classes=classes)
    val_dataset = BrainDataset(val_samples, transform=eval_transform, classes=classes)
    test_dataset = BrainDataset(test_samples, transform=eval_transform, classes=classes)

    num_classes = len(classes)
    # Classes are mildly imbalanced (train counts range ~1050-1450), so weight
    # the sampler rather than assume balance.
    targets = torch.tensor([label for _, label in train_samples])
    class_counts = torch.bincount(targets, minlength=num_classes).float()
    sample_weights = (1.0 / class_counts)[targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_dataset), replacement=True)

    train_collate_fn, eval_collate_fn = make_collate_fns(num_classes)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, collate_fn=train_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=eval_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=eval_collate_fn)

    return train_loader, val_loader, test_loader, classes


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
    epochs = 100

    train_loader, val_loader, test_loader, classes = get_datasets(image_size=384, batch_size=batch_size)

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
        num_classes=len(classes),
        model_ckpt="facebook/dinov3-vits16-pretrain-lvd1689m",
        dropout=0.5,
        image_size=384,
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

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    save_dir = "runs/" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_brain_" + f"_{model.__class__.__name__}/"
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
        "classes": classes,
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
    # before spawning visualize_brain.py as its own process, so it has room to
    # reload the backbone and run inference on the same GPU.
    del model, optimizer, lr_scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_ckpt_path = os.path.join(save_dir, "best.pt")
    visualize_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualize_brain.py")
    print(f"Running visualize_brain.py on {best_ckpt_path}...")
    subprocess.run([sys.executable, visualize_script, best_ckpt_path], check=True)


if __name__ == "__main__":
    main()
