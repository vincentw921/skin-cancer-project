import torch
import torch.nn as nn

from models.dinov3 import DinoV3ViTB16Classifier
from utils.config import save_run_config, optimizer_config, scheduler_config, model_config
from utils.logger import Logger

from torchvision import transforms

from torch.utils.data import DataLoader

import os
import datetime
import subprocess
import sys
import time

from datasets import load_dataset

# Standard CIFAR-100 per-channel statistics.
DATASET_MEAN = [0.5071, 0.4867, 0.4408]
DATASET_STD = [0.2675, 0.2565, 0.2761]

GRAD_CLIP_NORM = 1.0

# class EarlyStopping:
#     def __init__(self, patience=10, min_delta=0.001, mode="max"):
#         self.patience = patience
#         self.min_delta = min_delta
#         self.mode = mode
#         self.best = None
#         self.bad_epochs = 0
#         self.should_stop = False

#     def step(self, value):
#         if self.best is None:
#             self.best = value
#             return True  # improved

#         if self.mode == "max":
#             improved = value > self.best + self.min_delta
#         else:
#             improved = value < self.best - self.min_delta

#         if improved:
#             self.best = value
#             self.bad_epochs = 0
#             return True
#         else:
#             self.bad_epochs += 1
#             if self.bad_epochs >= self.patience:
#                 self.should_stop = True
#             return False

def grad_norm(module):
    total = 0
    for p in module.parameters():
        if p.grad is not None:
            total += p.grad.detach().norm(2).item() ** 2
    return total ** 0.5

def save_checkpoint(path, model, epoch, metric_name, metric_value):
    torch.save({
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "metric_name": metric_name,
        "metric_value": metric_value,
    }, path)

def _first_nonfinite(model):
    """Name of the first parameter/buffer containing a non-finite value, or None."""
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if not torch.isfinite(tensor).all():
            return name
    return None


def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, scaler):
    model.train()

    running_loss = 0.0
    num_samples = 0
    correct = 0

    for i, (images, labels) in enumerate(loader):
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
                f"Non-finite loss ({loss.item()}) at batch {i}. "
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
        
        # Acc
        true_labels = labels
        preds = logits.argmax(dim=1)
        correct += preds.eq(true_labels).sum().item()
        
        num_samples += batch_size

    return running_loss / num_samples, correct / num_samples

@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()

    correct = 0
    running_loss = 0.0
    num_samples = 0
    
    all_preds = []
    all_labels = []
    
    for i, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = images.size(0)
        
        # Loss
        running_loss += loss.item() * batch_size
        
        # Acc
        true_labels = labels
        preds = logits.argmax(dim=1)
        correct += preds.eq(true_labels).sum().item()
        
        all_preds.append(preds.cpu())
        all_labels.append(true_labels.cpu())
        
        num_samples += batch_size
    
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    return running_loss / num_samples, correct / num_samples

def fit(
    model,
    train_loader,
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

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    log_file = os.path.join(save_dir, "training.log")
    logger = Logger({"file": True, "trackio": True, "stdout": True, "filename": log_file},
            {'device': device.type, 'model': type(model).__name__, 'epochs': epochs, 'grad_clip': GRAD_CLIP_NORM,
             'batch_size': batch_size})
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.write(f"Trainable parameters: {trainable_params}\n")

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_test_acc = float("-inf")

    # early_stopper = EarlyStopping(
    #     patience=15,
    #     min_delta=0.001,
    #     mode="max"
    # )

    for epoch in range(epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=device,
            scaler=scaler,
        )

        test_loss, test_acc = validate_one_epoch(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
        )

        if scheduler is not None:
            scheduler.step()
            
        # early_stopper.step(test_acc)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(test_loss)
        history["val_acc"].append(test_acc)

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
            "test_loss": test_loss,
            "test_acc": test_acc,
            "elapsed": elapsed,
            **grad_norms,
        })

        save_checkpoint(os.path.join(save_dir, "last.pt"), model, epoch + 1, "test_acc", test_acc)
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            save_checkpoint(os.path.join(save_dir, "best.pt"), model, epoch + 1, "test_acc", test_acc)

        # if early_stopper.should_stop:
        #     print(f"Early stopping at epoch {epoch+1}")
        #     break


    test_loss, test_acc = validate_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )
    logger.write(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}\n")

    return history

def get_transforms(image_size):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop((image_size, image_size), scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.5, scale=(0.05, 0.10), ratio=(0.5, 2.0)),
        transforms.Normalize(mean=DATASET_MEAN, std=DATASET_STD)
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=DATASET_MEAN, std=DATASET_STD)
    ])
    return train_transform, val_transform

def get_datasets(image_size, batch_size, num_workers=0):
    dataset = load_dataset("uoft-cs/cifar100")
    class_names = dataset["train"].features["fine_label"].names
    num_classes = len(class_names)

    train_transform, val_transform = get_transforms(image_size)

    def apply_train_transform(batch):
        batch["pixel_values"] = [
            train_transform(img.convert("RGB"))
            for img in batch["img"]
        ]
        batch["labels"] = batch["fine_label"]
        return batch

    def apply_val_transform(batch):
        batch["pixel_values"] = [
            val_transform(img.convert("RGB"))
            for img in batch["img"]
        ]
        batch["labels"] = batch["fine_label"]
        return batch

    train_ds = dataset["train"].with_transform(apply_train_transform)
    test_ds = dataset["test"].with_transform(apply_val_transform)

    def collate_fn(batch):
        images = torch.stack([x["pixel_values"] for x in batch])
        labels = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        return images, labels

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    return train_loader, test_loader, num_classes, class_names

def main():
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

    batch_size = 16
    epochs = 30
    image_size = 224

    train_loader, test_loader, num_classes, _class_names = get_datasets(
        image_size=image_size, batch_size=batch_size,
    )

    model = DinoV3ViTB16Classifier(
        num_classes=num_classes,
        model_ckpt="facebook/dinov3-vits16-pretrain-lvd1689m",
        image_size=image_size,
        use_dw=True,
        dw_config={"norm_type": "group"},
        # lora_rank=4
    )

    model = model.to(device)

    optimizer, lr_scheduler = model.get_optimizer_scheduler()

    criterion = nn.CrossEntropyLoss()

    run_dir = "runs/"
    save_dir = run_dir + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_cifar_" + f"_{model.__class__.__name__}/"
    os.makedirs(save_dir, exist_ok=True)

    save_run_config(save_dir, {
        "model": model_config(model),
        "optimizer": optimizer_config(optimizer),
        "scheduler": scheduler_config(lr_scheduler),
        "criterion": {"class": type(criterion).__name__},
        "batch_size": batch_size,
        "epochs": epochs,
        "device": str(device),
    })

    history = fit(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        save_dir=save_dir,
        scheduler=lr_scheduler,
    )
    print(f"Training complete. Checkpoints and config saved to {save_dir}")

    # Free the training process's GPU memory (model, optimizer state, etc.)
    # before spawning visualize_cifar.py as its own process, so it has room
    # to reload the backbone and run inference on the same GPU.
    del model, optimizer, lr_scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_ckpt_path = os.path.join(save_dir, "best.pt")
    visualize_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualize_cifar.py")
    print(f"Running visualize_cifar.py on {best_ckpt_path}...")
    subprocess.run([sys.executable, visualize_script, best_ckpt_path], check=True)

if __name__ == "__main__":
    main()