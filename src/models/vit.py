import os
import torch
import torch.nn as nn

from transformers import AutoImageProcessor, ViTConfig, ViTModel


class ViTBasePatch32_384Classifier(nn.Module):
    """
    Plug-and-play classifier around google/vit-base-patch32-384.

    Expects:
        x: float tensor of shape (B, 3, H, W)

    Returns:
        logits: (B, num_classes)
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 384,
        pretrained: bool = True,
        model_ckpt: str = "google/vit-base-patch32-384",
        freeze_backbone: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.image_size = image_size
        self.freeze_backbone = freeze_backbone
        self.dropout = dropout
        self.model_ckpt = model_ckpt
        self.pretrained = pretrained

        self.processor = AutoImageProcessor.from_pretrained(model_ckpt)

        if pretrained:
            config = ViTConfig.from_pretrained(model_ckpt)
        else:
            config = ViTConfig()

        config.num_labels = num_classes
        config.image_size = image_size
        config.id2label = {i: f"class_{i}" for i in range(num_classes)}
        config.label2id = {v: k for k, v in config.id2label.items()}

        if pretrained:
            backbone = ViTModel.from_pretrained(model_ckpt, config=config)
        else:
            backbone = ViTModel(config)

        self.backbone = backbone

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        hidden = self.backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=x)

        # CLS token embedding
        feats = out.last_hidden_state[:, 0]   # (B, hidden)

        logits = self.head(feats)
        return logits

    def save_model(self, path: str):
        os.makedirs(path, exist_ok=True)

        self.backbone.save_pretrained(path)
        self.processor.save_pretrained(path)
        torch.save(self.head.state_dict(), os.path.join(path, "head.pt"))

        meta = {
            "num_classes": self.num_classes,
            "image_size": self.image_size,
            "freeze_backbone": self.freeze_backbone,
            "dropout": self.dropout,
            "model_ckpt": self.model_ckpt,
            "pretrained": self.pretrained,
        }
        torch.save(meta, os.path.join(path, "meta.pt"))

    @classmethod
    def load_model(cls, path: str) -> "ViTBasePatch32_384Classifier":
        meta = torch.load(os.path.join(path, "meta.pt"), map_location="cpu")

        model = cls(
            num_classes=meta["num_classes"],
            image_size=meta["image_size"],
            pretrained=False,
            model_ckpt=meta["model_ckpt"],
            freeze_backbone=meta["freeze_backbone"],
            dropout=meta["dropout"],
        )

        model.processor = AutoImageProcessor.from_pretrained(path)
        model.backbone = ViTModel.from_pretrained(path)

        head_sd = torch.load(os.path.join(path, "head.pt"), map_location="cpu")
        model.head.load_state_dict(head_sd)

        return model
    
    def get_train_parameters(self):
        training_params = {
            "batch_size": 16,
            "epochs": 250,
            "ema_decay": 0.999,
            "image_size": self.backbone.config.image_size,
        }
        return training_params

    def get_optimizer_scheduler(self):
        if self.freeze_backbone:
            params = [
                {"params": self.head.parameters(), "lr": 1e-2, "weight_decay": 1e-4},
            ]
        else:
            params = [
                {"params": self.backbone.parameters(), "lr": 1e-4, "weight_decay": 1e-4},
                {"params": self.head.parameters(), "lr": 1e-3, "weight_decay": 1e-4},
            ]

        optimizer = torch.optim.SGD(params=params, momentum=0.9)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=30,
            T_mult=2,
            eta_min=1e-6,
            last_epoch=-1,
        )
        return optimizer, lr_scheduler