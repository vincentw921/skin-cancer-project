import torch
import torch.nn as nn
import torch.nn.functional as F

import ham10000_dataset.dataset as dataset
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
            predicted = logits.argmax(1)
            labels = labels.argmax(1)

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
        
        train_loader, test_loader, val_loader = model.get_datasets()

        criterion = nn.CrossEntropyLoss()

        # ema_model = ema.ModelEMA(model, decay=self.ema_decay)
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

                with torch.amp.autocast(device_type='cuda', dtype=torch.float16): # change to bfloat16 if needed
                    logits = model(images)
                    loss = criterion(logits, labels) # One hot encoded labels
                
                if not torch.isfinite(loss):
                    logger.write(f"Loss is {loss}, stopping training\n")
                    return best_model, None

                scaler.scale(loss).backward()

                if (i + 1) % self.accumulate_steps == 0:
                    if self.grad_clip is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    # ema_model.update(model)
                    scheduler.step()

                running_loss += loss.item()
                true_labels = labels.argmax(dim=1)
                preds = logits.argmax(dim=1)
                correct += preds.eq(true_labels).sum().item()
                total += labels.size(0)

            train_acc = 100. * correct / total

            # Valid results
            # ema_model.apply_shadow(model)
            model.eval()
            
            all_probs = []
            all_preds = []
            all_labels = []
            
            valid_correct = 0
            valid_total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                    logits = model(images)
                    
                    if torch.isnan(logits).any() or torch.isinf(logits).any():
                        logger.write("NaN/Inf in eval logits\n")
                        raise RuntimeError("NaN/Inf in eval logits")
                    
                    true_labels = labels.argmax(dim=1)
                    preds = logits.argmax(dim=1)
                    
                    # Probabilities for AUC (stable softmax)
                    # subtract max per-row before exp to avoid overflow
                    logits32 = logits.float()
                    logits32 = logits32 - logits32.max(dim=1, keepdim=True).values
                    probs = torch.exp(logits32)
                    probs_sum = probs.sum(dim=1, keepdim=True)
                    probs = probs / probs_sum
                    
                    # Track metrics
                    all_probs.append(F.softmax(logits, dim=1).detach().cpu().numpy())
                    all_preds.append(preds.detach().cpu().numpy())
                    all_labels.append(true_labels.detach().cpu().numpy())

                    valid_correct += preds.eq(true_labels).sum().item()
                    valid_total += true_labels.size(0)

            valid_acc = 100. * valid_correct / valid_total
            prfs = precision_recall_fscore_support(
                np.concatenate(all_labels), 
                np.concatenate(all_preds), 
                average='weighted',
                zero_division=0
            )
            valid_precision = prfs[0]
            valid_recall = prfs[1]
            valid_f1_score = prfs[2]
            valid_support = prfs[3]
            valid_auc_score = roc_auc_score(
                np.concatenate(all_labels), 
                np.concatenate(all_probs), 
                multi_class='ovr'
            )

            if valid_acc > best_acc:
                best_acc = valid_acc
                best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            # ema_model.restore(model)

            logger.write_dict({
                "epoch": epoch + 1,
                "train_loss": running_loss / len(train_loader),
                "train_accuracy": train_acc,
                
                "valid_accuracy": valid_acc,
                "valid_precision": valid_precision,
                "valid_recall": valid_recall,
                "valid_f1": valid_f1_score,
                "valid_support": valid_support,
                "valid_auc": valid_auc_score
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