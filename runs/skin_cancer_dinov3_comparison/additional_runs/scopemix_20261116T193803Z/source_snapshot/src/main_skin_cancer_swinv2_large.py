import os
import datetime
import json
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, default_collate
from torchvision import transforms
from torchvision.transforms import v2
from PIL import Image

from ham10000_dataset.dataset import OneHotIdentity, get_class_weights, resplit_data
from models.swinv2_classifier import SwinV2Classifier
from utils.config import save_run_config, optimizer_config, scheduler_config, model_config
from utils.logger import Logger

# Same skin-cancer training pipeline as main_skin_cancer.py, with the
# DINOv3 backbone swapped for Swin Transformer V2, to compare how
# `adapter_scales` behave across backbone architectures under an otherwise
# identical dw_config/training regime. See models/swinv2_classifier.py --
# unlike the CLS-token architectures, Swin adapts *every* block (including
# the last) since its mean-pooled output has no dead-adapter layer.

METADATA_PATH = "/scr2/vincew/skin-cancer-research/classification_cleaned.csv"
IMAGE_DIR = "/scr2/vincew/skin-cancer-research/classification_images"

CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

# Measured per-channel over the resplit_data() train split at 384x384; reused
# as-is since RGB channel mean/std is approximately resolution-invariant.
DATASET_MEAN = [0.7633, 0.5452, 0.5696]
DATASET_STD = [0.1409, 0.1532, 0.1703]

MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 1.0
CUTMIX_MIXUP_ONEHOT_PROBS = [0.4, 0.4, 0.2]
GRAD_CLIP_NORM = 1.0


def rgb_loader(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class SkinCancerDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image_path = os.path.join(self.image_dir, row["image"] + ".jpg")

        image = rgb_loader(image_path)
        image = self.transform(image)

        return image, int(row["label"])


def get_transforms(image_size):
    train_transform = transforms.Compose([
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
    full_df = pd.read_csv(METADATA_PATH)
    train_df, val_df, test_df = resplit_data(full_df)

    train_transform, eval_transform = get_transforms(image_size)

    train_dataset = SkinCancerDataset(train_df, IMAGE_DIR, transform=train_transform)
    val_dataset = SkinCancerDataset(val_df, IMAGE_DIR, transform=eval_transform)
    test_dataset = SkinCancerDataset(test_df, IMAGE_DIR, transform=eval_transform)

    num_classes = len(CLASS_NAMES)
    sample_weights = get_class_weights(train_df, training=True, quiet=True)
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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Lower than the other runs' batch_size=16: at image_size=384 with
    # window_size=24, this checkpoint's largest-stage attention (window
    # count x window_size^2 relative-position-bias terms) OOM'd a 24GB GPU
    # at batch 16 on the very first forward pass. Halved rather than
    # dropping image_size, to keep this run at the checkpoint's own native
    # resolution like the others.
    batch_size = 8
    epochs = 100

    dw_config = {
        "pointwise_mix": True,
        "pointwise_mix_mode": "grouped",
        "pointwise_mix_groups": 8,
        "spatial_gating": False,
        "norm_type": "group",
        "norm_position": "post",
        "groupnorm_groups": 8,
        "channel_shuffle": False,
    }

    model = SwinV2Classifier(
        num_classes=len(CLASS_NAMES),
        # model_ckpt="microsoft/swinv2-base-patch4-window8-256",
        # model_ckpt="microsoft/swinv2-small-patch4-window8-256",
        model_ckpt="microsoft/swinv2-large-patch4-window12to24-192to384-22kto1k-ft",
        # This checkpoint was progressively fine-tuned across window/resolution
        # stages up to 384 (see the "192to384" in its name); using the upper
        # end of that range rather than matching the small/base runs' 256.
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

    # Microsecond precision + checkpoint tag: two same-class runs (e.g. two
    # SwinV2Classifier launches) started within the same second used to
    # collide on this path and silently interleave writes into the same
    # training.log/checkpoints -- see project_alternative_backbones memory.
    model_tag = model.model_ckpt.split("/")[-1]
    save_dir = "runs/" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f") + "_skincancer_" + f"_{model.__class__.__name__}_{model_tag}/"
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

    train_loader, val_loader, test_loader = get_datasets(image_size=model.image_size, batch_size=batch_size)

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

    print(f"Done. (No visualize_skin_cancer.py step -- that script is DINOv3-specific.)")


if __name__ == "__main__":
    main()
