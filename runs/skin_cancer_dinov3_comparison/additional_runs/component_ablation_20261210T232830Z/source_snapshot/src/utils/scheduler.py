import torch
import math

def build_cosine_scheduler(optimizer, warmup_epochs, total_epochs, base_lr, min_lr=0.0, steps_per_epoch=1):
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step):
        # Linear warmup
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        # Cosine decay
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr / base_lr + (1 - min_lr / base_lr) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)