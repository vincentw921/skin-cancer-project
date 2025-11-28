# models/dinov3_vitb16.py
import os

import torch
import torch.nn as nn

from transformers import (
    DINOv3ViTConfig,
    DINOv3ViTModel,
    AutoImageProcessor,
    AutoModel
)

from peft import LoraConfig, get_peft_model, TaskType, PeftModel

class DinoV3ViTB16Classifier(nn.Module):
    """
    Plug-and-play classifier around Hugging Face DINOv2 ViT-B/16.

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
    freeze_backbone : bool
        If True, freezes all transformer layers and only trains the classifier head.
    dropout : float
        Extra dropout before the final classifier head.
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        pretrained: bool = True,
        model_ckpt: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        freeze_backbone: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.processor = AutoImageProcessor.from_pretrained(model_ckpt)
        
        # Build config with the correct label count
        config = DINOv3ViTConfig.from_pretrained(model_ckpt) if pretrained else DINOv3ViTConfig()
        config.num_labels = num_classes
        config.id2label = {i: f"class_{i}" for i in range(num_classes)}
        config.label2id = {v: k for k, v in config.id2label.items()}
        
        if pretrained:
            backbone = AutoModel.from_pretrained(
                model_ckpt,
                dtype=torch.float32,
                attn_implementation="sdpa",
            )
            backbone.config = config
        else:
            backbone = DINOv3ViTModel(config)

        backbone.config.image_size = image_size
        self.backbone = backbone

        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for name, p in self.backbone.named_parameters():
                if not name.startswith("classifier"):
                    p.requires_grad = False

        # Create classifier head
        hidden = backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )
    
    @property
    def device(self):
        return next(self.backbone.parameters()).device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns raw logits (B, num_classes)
        """
        out = self.backbone(pixel_values=x)
        feats = out.pooler_output  # (B, hidden)
        return self.head(feats)  # (B, num_classes)

    def save_model(self, path: str):
        """
        Save model and processor to a directory for later reloading with
        `DinoV2ViTB16Classifier.from_pretrained(path)`.
        """
        
        # Only save the trained classifier head + normalization stats
        if not self.freeze_backbone:
            self.backbone.save_pretrained(path)
        head_sd = {k: v.cpu() for k, v in self.head.state_dict().items()}
        torch.save(head_sd, os.path.join(path, "head.pt"))
        self.processor.save_pretrained(path)
    
    @classmethod
    def load_model(cls, path: str) -> "DinoV3ViTB16Classifier":
        """
        Load model and processor from a directory previously saved with
        `DinoV3ViTB16Classifier.save(path)`.
        """
        processor = AutoImageProcessor.from_pretrained(path)
        classifier = nn.Sequential(*list(DINOv3ViTModel.from_pretrained(path).classifier.children()))

        # Build a dummy config to get the correct number of classes
        config = DINOv3ViTConfig.from_pretrained(path)
        num_classes = config.num_labels

        model = cls(num_classes=num_classes, pretrained=False)
        model.processor = processor

        return model
    
    def get_optimizer_scheduler(self):
        if (self.freeze_backbone):
            params = [
                {"params": self.head.parameters(), "lr": 1e-2, "weight_decay": 1e-4},
            ]
        else:
            params = [
                {"params": self.backbone.parameters(), "lr": 1e-3, "weight_decay": 1e-4},
                {"params": self.head.parameters(), "lr": 1e-2, "weight_decay": 1e-4},
            ]
        optimizer = torch.optim.SGD(params=params, momentum=0.9, lr=0.001)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=30, T_mult=2, eta_min=1e-6, last_epoch=-1
        )
        return optimizer, lr_scheduler
    
    def get_train_parameters(self):
        training_params = {
            "batch_size": 16,
            "epochs": 250,
            "ema_decay": 0.99,
            "image_size": self.backbone.config.image_size,
        }
        return training_params


def unfreeze_last_n_blocks(model: nn.Module, n: int):
    base = getattr(model, "base_model", None)
    if base is None:
        raise ValueError("Model does not have a ViT encoder with layers")
    layers = base.layer
    L = len(layers)
    n = max(0, min(n, L))
    for i, block in enumerate(layers[-n:], start=L-n):
        for p in block.parameters():
            p.requires_grad = True

class DinoV3ViTL16Classifier(nn.Module):
    """
    ViT-L/16 with **LoRA adapters always enabled**.

    - Input: (B,3,H,W) floats in [0,1] or [0,255]; pass raw tensor, we don't call processor here.
    - Output: raw logits (B, num_classes)

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    image_size : int
        Input square size; backbone.config.image_size is set accordingly.
    pretrained : bool
        Load pretrained backbone weights from `model_ckpt`.
    model_ckpt : str
        e.g. "facebook/dinov3-vitl16" or "facebook/dinov2-large".
    dropout : float
        Dropout before the final classifier head.
    lora_r : int
        LoRA rank.
    lora_alpha : int
        LoRA alpha (scaling).
    lora_dropout : float
        LoRA dropout.
    lora_targets : tuple[str,...]
        Module name suffixes to target (auto-filtered to existing modules). Uses only query, key, and output projection modules.
    unfreeze_last_n_blocks : int
        Additionally unfreeze the last N encoder blocks (hybrid finetune).
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        pretrained: bool = True,
        model_ckpt: str = "facebook/dinov3-vitl16-pretrain-lvd1689m",
        dropout: float = 0.0,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        unfreeze_last_n: int = 0,
    ):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(model_ckpt)

        # ---- Backbone ----
        if pretrained:
            backbone = AutoModel.from_pretrained(
                model_ckpt,
                torch_dtype=torch.float32,
                attn_implementation="sdpa",
            )
        else:
            cfg = DINOv3ViTConfig(image_size=image_size)
            backbone = DINOv3ViTModel(cfg)
        
        print(backbone)

        backbone.config.image_size = image_size
        backbone.config.num_labels = num_classes

        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj","k_proj", "v_proj", "o_proj"],
            modules_to_save=[],
            bias="none",
        )

        backbone = get_peft_model(backbone, lora_cfg)

        self.backbone = backbone

        hidden = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

        # ---- Freezing policy ----
        
        # if unfreeze_last_n > 0:
        #     unfreeze_last_n_blocks(self.backbone, 0)
        
        for p in self.head.parameters():
            p.requires_grad = True
            
        print(self.backbone)
            
        lora_trainables = [(n, p) for n, p in self.backbone.named_parameters() if "lora_" in n and p.requires_grad]
        base_trainables = [(n, p) for n, p in self.backbone.named_parameters() if "lora_" not in n and p.requires_grad]
        print(f"LoRA trainable tensors: {len(lora_trainables)}")
        print(f"Base (non-LoRA) trainable tensors: {len(base_trainables)}")  # should be 0 unless you unfreeze something

    @property
    def device(self):
        return next(self.head.parameters()).device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=x)
        feats = getattr(out, "pooler_output", None)
        if feats is None:
            feats = out.last_hidden_state[:, 0, :]
        return self.head(feats)

    # --- Opt/Sched for LoRA always-on ---
    def get_optimizer_scheduler(self, base_lr=1e-4, lora_lr=1e-3, head_lr=1e-3, weight_decay=0.05):
        base_params, lora_params, head_params = [], [], list(self.head.parameters())
        for n, p in self.backbone.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in n:
                lora_params.append(p)
            else:
                base_params.append(p)

        param_groups = []
        # if base_params:
        #     param_groups.append({"params": base_params, "lr": base_lr, "weight_decay": weight_decay})
        # if lora_params:
        #     param_groups.append({"params": lora_params, "lr": lora_lr, "weight_decay": 0.0})
        # param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})

        optimizer = torch.optim.AdamW(list(self.backbone.parameters()) + list(self.head.parameters()), lr=lora_lr, betas=(0.9, 0.999))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=30, T_mult=2, eta_min=1e-6
        )
        return optimizer, scheduler

    def get_train_parameters(self):
        return {
            "batch_size": 4,
            "epochs": 300,
            "ema_decay": 0.99,
            "image_size": self.backbone.config.image_size,
            "accumulate_steps": 4, # to simulate batch size 16 on 4GB GPUs
        }

    # ---- Save / Load (LoRA-aware, always adapters) ----
    def save_model(self, path: str, merge_lora: bool = False):
        os.makedirs(path, exist_ok=True)
        torch.save(self.head.state_dict(), os.path.join(path, "head.pt"))
        self.processor.save_pretrained(path)
        if merge_lora:
            # Merge adapters into base weights and save a full HF model
            merged = self.backbone.merge_and_unload()
            merged.save_pretrained(path)
        else:
            # Save only adapters (small); base ckpt is referenced by `model_ckpt`
            self.backbone.save_pretrained(os.path.join(path, "lora_adapters"))

    @classmethod
    def load_model(cls, path: str, model_ckpt: str = "facebook/dinov3-vitl16"):
        processor = AutoImageProcessor.from_pretrained(path)
        base = AutoModel.from_pretrained(model_ckpt)

        # Recreate with same label count
        num_classes = getattr(base.config, "num_labels", None)
        if num_classes is None or num_classes == 0:
            num_classes = base.config.hidden_size  # fallback; will be overwritten by head load

        model = cls(num_classes=num_classes, pretrained=False, model_ckpt=model_ckpt)
        model.processor = processor
        model.backbone = base

        # Attach adapters
        adapters_dir = os.path.join(path, "lora_adapters")
        if os.path.isdir(adapters_dir):
            model.backbone = PeftModel.from_pretrained(model.backbone, adapters_dir)

        # Load head
        head_sd = torch.load(os.path.join(path, "head.pt"), map_location="cpu")
        model.head.load_state_dict(head_sd)
        return model
