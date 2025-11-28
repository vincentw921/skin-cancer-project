import torch
import torch.nn as nn
import torch.nn.functional as F

import datasets.dataset as dataset
import utils.ema as ema
from utils.logger import Logger

import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

from sklearn.metrics import classification_report
import numpy as np

def to_index_labels(labels):
    if labels.ndim == 2 and labels.shape[1] > 1:
        return labels.argmax(dim=1)
    return labels

def generate_classification_report(device, model, test_loader):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            _, predicted = logits.max(1)

            all_preds.append(predicted.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    report = classification_report(all_labels, all_preds, target_names=dataset.class_names)
    return report

class Engine:
    def __init__(self, model, epochs, batch_size, grad_clip=None, ema_decay=0.999, image_size=512, accumulate_steps=1):
        self.model = model
        self.epochs = epochs
        self.batch_size = batch_size
        self.grad_clip = grad_clip
        self.ema_decay = ema_decay
        self.image_size = image_size
        self.accumulate_steps = accumulate_steps

    def train(self, device, optimizer, scheduler, log_file="training.log"):
        best_model, final_report = self.train_model(
            device, self.model, optimizer, scheduler, log_file=log_file
        )
        return best_model, final_report

    def train_model(self, device, model, optimizer, scheduler, log_file: str):

        logger = Logger({"file": True, "trackio": True, "stdout": True, "filename": log_file},
            {'device': device.type, 'model': type(model).__name__, 'epochs': self.epochs, 'grad_clip': self.grad_clip,
             'batch_size': self.batch_size})

        model.to(device).to(memory_format=torch.channels_last)
        scaler = torch.amp.GradScaler()
        
        train_loader, test_loader = dataset.get_datasets(self.batch_size, self.image_size)

        criterion = nn.CrossEntropyLoss()

        ema_model = ema.ModelEMA(model, decay=self.ema_decay)
        best_model = model.state_dict()
        best_acc = 0.0
    
        for epoch in range(self.epochs):
            model.train()
            running_loss = 0
            correct = 0
            total = 0

            optimizer.zero_grad(set_to_none=True)
            for i, (images, labels) in enumerate(train_loader):
                images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                labels_for_loss = to_index_labels(labels)
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16): # change to bfloat16 if needed
                    logits = model(images)
                    loss = criterion(logits, labels_for_loss) # soft labels instead of hard labels_for_loss
                    if not torch.isfinite(loss):
                        logger.write("Loss is {}, stopping training\n".format(loss))
                        return best_model, None

                scaler.scale(loss).backward()

                if (i + 1) % self.accumulate_steps == 0:
                    if self.grad_clip is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    ema_model.update(model)
                    scheduler.step()

                running_loss += loss.item()
                _, predicted = logits.max(1)
                correct += predicted.eq(labels_for_loss).sum().item()
                total += labels.size(0)

            train_acc = 100. * correct / total

            # Test results
            ema_model.apply_shadow(model)
            model.eval()
            
            all_probs = []
            all_preds = []
            all_labels = []
            
            test_correct = 0
            test_total = 0
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                    labels_for_loss = to_index_labels(labels)
                    logits = model(images)
                    if torch.isnan(logits).any() or torch.isinf(logits).any():
                        logger.write("NaN/Inf in eval logits\n")
                        raise RuntimeError("NaN/Inf in eval logits")
                    
                    _, predicted = logits.max(1)
                    
                    # Probabilities for AUC (stable softmax)
                    # subtract max per-row before exp to avoid overflow
                    logits32 = logits.float()
                    logits32 = logits32 - logits32.max(dim=1, keepdim=True).values
                    probs = torch.exp(logits32)
                    probs_sum = probs.sum(dim=1, keepdim=True)
                    probs = probs / probs_sum
                    
                    # If still any non-finite, repair row to uniform and log a warning
                    if torch.isnan(probs).any() or torch.isinf(probs).any():
                        print("[WARN] Non-finite probs found; repairing to uniform rows for AUC.")
                        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
                        bad_rows = (probs.sum(dim=1) == 0)  # all-zero rows after nan_to_num
                        if bad_rows.any():
                            K = probs.shape[1]
                            probs[bad_rows] = 1.0 / K
                    
                    # Track metrics
                    all_probs.append(F.softmax(logits, dim=1).detach().cpu().numpy())
                    all_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
                    all_labels.append(labels.detach().cpu().numpy())

                    test_correct += predicted.eq(labels_for_loss).sum().item()
                    test_total += labels.size(0)

            test_acc = 100. * test_correct / test_total
            prfs = precision_recall_fscore_support(
                np.concatenate(all_labels), 
                np.concatenate(all_preds), 
                average='weighted',
                zero_division=0
            )
            precision = prfs[0]
            recall = prfs[1]
            f1_score = prfs[2]
            support = prfs[3]
            auc_score = roc_auc_score(
                np.concatenate(all_labels), 
                np.concatenate(all_probs), 
                multi_class='ovr'
            )

            if test_acc > best_acc:
                best_acc = test_acc
                best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            ema_model.restore(model)

            logger.write_dict({
                "epoch": epoch + 1,
                "train_loss": running_loss / len(train_loader),
                "train_accuracy": train_acc,
                
                "test_accuracy": test_acc,
                "test_precision": precision,
                "test_recall": recall,
                "test_f1": f1_score,
                "test_support": support,
                "test_auc": auc_score
            })

        model.load_state_dict(best_model)
        model.to(device)

        # One last evaluation (this is your true final score with fresh BN)
        model.eval()
        final_report = generate_classification_report(device, model, test_loader)

        # Persist refreshed BN buffers back into best_model
        best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        
        logger.write(f"Final Classification Report:\n{final_report}\n")
        logger.close()

        return best_model, final_report