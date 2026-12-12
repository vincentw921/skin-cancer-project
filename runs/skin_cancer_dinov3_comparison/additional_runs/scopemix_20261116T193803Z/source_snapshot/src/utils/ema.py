# ema.py
import torch

class ModelEMA:
    def __init__(self, model, decay=0.9997, device=None):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        dev = device

        with torch.no_grad():
            # track trainable params
            for name, p in model.named_parameters():
                if p.requires_grad:
                    self.shadow[name] = p.detach().clone().to(dev if dev else p.device)

            # track FLOAT buffers only (e.g., BN running_mean/var) — skip longs/bools
            for name, b in model.named_buffers():
                if b.dtype.is_floating_point:
                    self.shadow[f"buf::{name}"] = b.detach().clone().to(dev if dev else b.device)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        one_minus = 1.0 - d

        for name, p in model.named_parameters():
            if p.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach(), alpha=one_minus)

        for name, b in model.named_buffers():
            key = f"buf::{name}"
            if key in self.shadow:
                # only float buffers were registered
                self.shadow[key].mul_(d).add_(b.detach(), alpha=one_minus)

    def apply_shadow(self, model):
        """Swap model params/float-buffers with EMA for eval."""
        self.backup = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad and name in self.shadow:
                    self.backup[name] = p.detach().clone()
                    p.copy_(self.shadow[name])
            for name, b in model.named_buffers():
                key = f"buf::{name}"
                if key in self.shadow:
                    self.backup[key] = b.detach().clone()
                    b.copy_(self.shadow[key])

    def restore(self, model):
        """Restore original weights/buffers after eval."""
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in self.backup:
                    p.copy_(self.backup[name])
            for name, b in model.named_buffers():
                key = f"buf::{name}"
                if key in self.backup:
                    b.copy_(self.backup[key])
        self.backup = {}
