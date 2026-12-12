# models/dinov3_vitb16.py
import os

import torch
import torch.nn as nn

import torch.nn.functional as F

from transformers import (
    AutoConfig,
    AutoModel
)

from models.lora import apply_lora_to_qv, lora_state_dict, load_lora_state_dict

class DinoV3Aux(nn.Module):
    """
    Plug-and-play classifier around Hugging Face DINOv3 ViT.

    - Expects input: float tensor of shape (B, 3, H, W), range either [0,1] or [0,255].
    - Returns raw logits of shape (B, num_classes).

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    pretrained : bool
        Load pretrained DINOv2 backbone weights.
    model_ckpt : str
        HF model id (e.g., 'dinov3-vit7b16-pretrain-lvd1689m' or 'facebook/dinov3-vit7b16-pretrain-lvd1689m'
        ImageNet1k-head variant if you want to start from a pretrained head).
    dropout : float
        Extra dropout before the final classifier head.
    lora_rank : int
        Rank of a LoRA adapter applied to the Q and V projections of every backbone
        transformer block. If 0, LoRA is skipped and the backbone is left as-is
        (trainable, per `get_optimizer_scheduler`). If > 0, the backbone is frozen
        before the LoRA adapters are attached, so only the LoRA weights (plus the
        heads) are trained.
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        model_ckpt: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        dropout: float = 0.0,
        lora_rank: int = 0,
    ):
        super().__init__()

        # Image size must be divisible by 16 (conv embedding)
        assert image_size % 16 == 0

        self.num_classes = num_classes
        self.image_size = image_size
        self.dropout = dropout
        self.model_ckpt = model_ckpt
        self.lora_rank = lora_rank
        
        self.height = image_size // 16
        self.width = image_size // 16
        
        # Build config with the correct label count
        config = AutoConfig.from_pretrained(
            model_ckpt,
            num_labels=num_classes,
            id2label={i: f"class_{i}" for i in range(num_classes)},
            label2id={f"class_{i}": i for i in range(num_classes)},
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
        )


        backbone = AutoModel.from_pretrained(
            model_ckpt,
            config=config,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )

        backbone.config.image_size = image_size
        self.backbone = backbone

        # LoRA adapters on Q/V projections; freezes the backbone first
        if lora_rank > 0:
            for param in self.backbone.parameters():
                param.requires_grad = False
            apply_lora_to_qv(self._backbone_layers(), lora_rank)

        # Create classifier head
        hidden = backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )
        
        hidden_size = self.backbone.config.hidden_size
        
        decoder_size = max(hidden_size // 4, 64)
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(hidden_size, decoder_size, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_size, 1, kernel_size=1),
        )
    
    @property
    def device(self):
        return next(self.backbone.parameters()).device

    def _backbone_layers(self):
        if hasattr(self.backbone, "model"):
            return self.backbone.model.layer
        return self.backbone.layer

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns raw logits (B, num_classes)
        """
        out = self.backbone(
            pixel_values=x,
            return_dict=True
        )
        class_logits = self.head(out.pooler_output)
        
        patch_count = self.height * self.width
        patch_tokens = out.last_hidden_state[:, -patch_count:, :]
        batch_size, actual_patch_count, hidden_size = patch_tokens.shape
        
        patch_features = patch_tokens.transpose(1, 2).reshape(
            batch_size,
            hidden_size,
            self.height,
            self.width,
        )
        
        seg_logits = self.segmentation_head(patch_features)
        seg_logits = F.interpolate(
            seg_logits,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        
        return class_logits, seg_logits

    def save_model(self, path: str):
        os.makedirs(path, exist_ok=True)

        # Save backbone
        self.backbone.save_pretrained(path)

        # Save LoRA adapter weights (trained; the backbone's own weights are frozen
        # and unchanged from `model_ckpt`, so only the LoRA A/B tensors matter here)
        if self.lora_rank > 0:
            torch.save(lora_state_dict(self.backbone), os.path.join(path, "lora.pt"))

        # Save head weights
        torch.save(self.head.state_dict(), os.path.join(path, "head.pt"))

        # Save extra metadata needed to rebuild wrapper
        meta = {
            "num_classes": self.num_classes,
            "image_size": self.image_size,
            "dropout": self.dropout,
            "model_ckpt": self.model_ckpt,
            "lora_rank": self.lora_rank,
        }
        torch.save(meta, os.path.join(path, "meta.pt"))

    @classmethod
    def load_model(cls, path: str) -> "DinoV3Aux":
        meta = torch.load(os.path.join(path, "meta.pt"), map_location="cpu")

        model = cls(
            num_classes=meta["num_classes"],
            image_size=meta["image_size"],
            model_ckpt=meta["model_ckpt"],
            dropout=meta["dropout"],
            lora_rank=meta.get("lora_rank", 0),
        )

        if model.lora_rank > 0:
            # The backbone's LoRA wrapping isn't reconstructable from a plain
            # AutoModel.from_pretrained call, so keep the freshly-built (frozen)
            # backbone from `cls(...)` and only load the trained LoRA weights.
            lora_sd = torch.load(os.path.join(path, "lora.pt"), map_location="cpu")
            load_lora_state_dict(model.backbone, lora_sd)
        else:
            model.backbone = AutoModel.from_pretrained(
                path,
                dtype=torch.float32,
                attn_implementation="eager"
            )

        head_sd = torch.load(os.path.join(path, "head.pt"), map_location="cpu")
        model.head.load_state_dict(head_sd)

        return model
    
    def get_optimizer_scheduler(self, n_epochs):
        params = [
            {"params": [p for p in self.backbone.parameters() if p.requires_grad], "lr": 2e-5},
            {"params": self.segmentation_head.parameters(), "lr": 1e-3},
            {"params": self.head.parameters(), "lr": 1e-4},
        ]
        optimizer = torch.optim.AdamW(params=params, weight_decay=1e-4)
        # lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        #     optimizer, T_0=30, T_mult=2, eta_min=1e-6
        # )
        
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=40,
            eta_min=1e-6
        )
        return optimizer, lr_scheduler
    
    def get_train_parameters(self):
        training_params = {
            "batch_size": 16,
            "epochs": 300,
            "ema_decay": 0.999,
            "image_size": self.image_size,
        }
        return training_params