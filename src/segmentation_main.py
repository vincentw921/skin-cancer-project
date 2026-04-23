from models.FAT_Net import FAT_Net, get_datasets, BCEDiceLoss, DiceLoss

import torch

import os
import time
import datetime


@torch.no_grad()
def dice_score(logits, targets, threshold=0.5, eps=1e-7):
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    preds = preds.contiguous().view(preds.size(0), -1)
    targets = targets.contiguous().view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    denom = preds.sum(dim=1) + targets.sum(dim=1)

    dice = (2.0 * intersection + eps) / (denom + eps)
    return dice.mean().item()

# ----------------------------
# Train / Validate
# ----------------------------

def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()

    running_loss = 0.0
    running_dice = 0.0
    num_samples = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        running_dice += dice_score(logits.detach(), masks) * batch_size
        num_samples += batch_size

    return running_loss / num_samples, running_dice / num_samples


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    running_dice = 0.0
    num_samples = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        running_dice += dice_score(logits, masks) * batch_size
        num_samples += batch_size

    return running_loss / num_samples, running_dice / num_samples


# ----------------------------
# Full training loop
# ----------------------------

def fit(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    epochs,
    save_dir,
    scheduler=None,
    use_amp=True,
):
    os.makedirs(save_dir, exist_ok=True)

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    
    # Logger
    from utils.logger import Logger
    
    log_file = os.path.join(save_dir, "training.log")
    logger = Logger({"file": True, "trackio": True, "stdout": True, "filename": log_file},
            {'device': device.type, 'model': type(model).__name__, 'epochs': epochs, 'grad_clip': None,
             'batch_size': 16})

    best_val_dice = -1.0
    history = {
        "train_loss": [],
        "train_dice": [],
        "val_loss": [],
        "val_dice": [],
    }

    for epoch in range(epochs):
        start_time = time.time()

        train_loss, train_dice = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
        )

        val_loss, val_dice = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_dice"].append(train_dice)
        history["val_loss"].append(val_loss)
        history["val_dice"].append(val_dice)

        elapsed = time.time() - start_time
        
        logger.write_dict({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_dice": train_dice,
            "val_loss": val_loss,
            "val_dice": val_dice
        })

        # last checkpoint
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": val_dice,
                "history": history,
            },
            os.path.join(save_dir, "last.pt"),
        )

        # best checkpoint
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_dice": val_dice,
                    "history": history,
                },
                os.path.join(save_dir, "best.pt"),
            )
            print(f"Saved new best model with val_dice={val_dice:.4f}")

    return history

def main():
    
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    model = FAT_Net(n_classes=1, n_channels=3)
    model = model.to(device)

    train_loader, test_loader, valid_loader = get_datasets(224)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    criterion = BCEDiceLoss()
    
    run_dir = "runs/"
    save_dir = run_dir + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{model.__class__.__name__}/"
    os.makedirs(save_dir, exist_ok=True)

    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=valid_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=50,
        save_dir=save_dir,
        scheduler=None,
        use_amp=True,
    )
    
    # Test best model
    best_checkpoint = torch.load(os.path.join(save_dir, "best.pt"), map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_loss, test_dice = validate_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )
    print(f"Test Loss: {test_loss:.4f}, Test Dice: {test_dice:.4f}")
    
    
if __name__ == "__main__":
    import os, traceback

    try:
        main()
    except Exception as e:
        print("An error occurred:")
        traceback.print_exc()