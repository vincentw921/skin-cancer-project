# models/dinov3_vitb16.py
import os

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.utils.data import WeightedRandomSampler

from einops import rearrange

from PIL import Image

from transformers import (
    DINOv3ViTConfig,
    DINOv3ViTModel,
    AutoModel
)

from peft import LoraConfig, get_peft_model, TaskType, PeftModel

from ham10000_dataset.dataset import get_class_weights, get_dataframes, train_collate_fn, test_collate_fn, training_image_dir, test_image_dir, valid_image_dir

class HAMDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_name = self.dataframe.iloc[idx]['image'] + ".jpg"
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        label = self.dataframe.iloc[idx]['label']

        if self.transform:
            image = self.transform(image)

        return image, label
    
def get_transforms(image_size=512):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop((image_size, image_size), scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandAugment(num_ops=2, magnitude=7),
        # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        # transforms.RandomErasing(p=0.5, scale=(0.05, 0.10), ratio=(0.5, 2.0)),
        transforms.Normalize(mean=[0.7635, 0.5461, 0.5705], 
                            std=[0.0896, 0.1183, 0.1329])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.7635, 0.5461, 0.5705], 
                            std=[0.0896, 0.1183, 0.1329])
    ])
    return train_transform, val_transform

def get_datasets(image_size):
    train_df, test_df, valid_df = get_dataframes()
    train_transform, val_transform = get_transforms(image_size)
    weights = get_class_weights(train_df, training=True)

    sampler = WeightedRandomSampler(weights, num_samples=len(train_df), replacement=True)

    # Print out class distributions for testing and validation datasets
    get_class_weights(test_df, training=False)
    get_class_weights(valid_df, training=False)
    
    train_dataset = HAMDataset(train_df, training_image_dir, transform=train_transform)
    test_dataset = HAMDataset(test_df, test_image_dir, transform=val_transform)
    val_dataset = HAMDataset(valid_df, valid_image_dir, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler, num_workers=4, collate_fn=train_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4, collate_fn=test_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4, collate_fn=test_collate_fn)

    return train_loader, test_loader, val_loader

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
        pool: str = 'cls',
        freeze_backbone: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        # Image size must be divisible by 16 (conv embedding)
        assert image_size % 16 == 0
        
        self.num_classes = num_classes
        self.image_size = image_size
        self.dropout = dropout
        self.model_ckpt = model_ckpt
        
        self.height = image_size // 16
        self.width = image_size // 16
        
        self.pool = pool
        
        # Build config with the correct label count
        config = DINOv3ViTConfig.from_pretrained(model_ckpt) if pretrained else DINOv3ViTConfig()
        config.num_labels = num_classes
        config.id2label = {i: f"class_{i}" for i in range(num_classes)}
        config.label2id = {v: k for k, v in config.id2label.items()}
        
        print(config)
        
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
        
        # print(self.backbone)
        
        # DWConv
        dim = 384
        self.gelu = nn.GELU()
        self.convs = nn.ModuleList()
        self.batchnorms = nn.ModuleList()
        
        for _ in range(len(self.backbone.layer)):
            self.convs.append(nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1, groups=dim))
            self.batchnorms.append(nn.BatchNorm2d(dim))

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
        
        # Positional Embeddings
        hidden_states = self.backbone.embeddings(x)
        position_embeddings = self.backbone.rope_embeddings(x)
        
        num_patch_tokens = self.height * self.width
        # 32 * 32 = 1024
        num_embeds = hidden_states.shape[1] - num_patch_tokens # Additional tokens?
        
        # print(hidden_states.shape)
        
        # print(num_patch_tokens)
        # print(num_embeds)
        
        for i, layer in enumerate(self.backbone.layer):
            shortcut = hidden_states[:, -num_patch_tokens:, :]
            shortcut = rearrange(shortcut, 'b (h w) d -> b d h w', h=self.height, w=self.width)
            shortcut = self.gelu(shortcut)
            shortcut = self.batchnorms[i](shortcut)
            shortcut = self.convs[i](shortcut)
            shortcut = rearrange(shortcut, 'b d h w -> b (h w) d')
            cls_tokens = torch.zeros(shortcut.shape[0], num_embeds, shortcut.shape[2], device=shortcut.device)
            shortcut = torch.cat((cls_tokens, shortcut), dim=1)
            
            hidden_states = layer(hidden_states, position_embeddings=position_embeddings)
            hidden_states = shortcut + hidden_states
            
        out = self.backbone.norm(hidden_states)
        # feats = out.pooler_output
        feats = feats = out[:, 1:].mean(dim=1) if self.pool == 'mean' else out[:, 0]
        
        # out = self.backbone(pixel_values=x)
        # feats = out.pooler_output  # (B, hidden)
        return self.head(feats)  # (B, num_classes)

    def save_model(self, path: str):
        os.makedirs(path, exist_ok=True)

        # Save backbone
        self.backbone.save_pretrained(path)
        
        # Save DW Conv
        torch.save(
            {
                "convs": self.convs.state_dict(),
                "batchnorms": self.batchnorms.state_dict()
            },
            os.path.join(path, "DWConv.pt"),
        )

        # Save head weights
        torch.save(self.head.state_dict(), os.path.join(path, "head.pt"))

        # Save extra metadata needed to rebuild wrapper
        meta = {
            "num_classes": self.num_classes,
            "image_size": self.image_size,
            "freeze_backbone": self.freeze_backbone,
            "dropout": self.dropout,
            "pool": self.pool,
            "model_ckpt": self.model_ckpt,
        }
        torch.save(meta, os.path.join(path, "meta.pt"))
        
    @classmethod
    def load_model(cls, path: str) -> "DinoV3ViTB16Classifier":
        meta = torch.load(os.path.join(path, "meta.pt"), map_location="cpu")

        model = cls(
            num_classes=meta["num_classes"],
            image_size=meta["image_size"],
            pretrained=False,
            model_ckpt=meta["model_ckpt"],
            pool=meta["pool"],
            freeze_backbone=meta["freeze_backbone"],
            dropout=meta["dropout"],
        )

        # model.processor = AutoImageProcessor.from_pretrained(path)
        model.backbone = DINOv3ViTModel.from_pretrained(path)
        
        dwconv_sd = torch.load(os.path.join(path, "DWConv.pt"), map_location="cpu")
        model.convs.load_state_dict(dwconv_sd["convs"])
        model.batchnorms.load_state_dict(dwconv_sd["batchnorms"])

        head_sd = torch.load(os.path.join(path, "head.pt"), map_location="cpu")
        model.head.load_state_dict(head_sd)

        return model
    
    def get_optimizer_scheduler(self):
        if (self.freeze_backbone):
            params = [
                {"params": self.head.parameters(), "lr": 1e-2},
            ]
        else:
            params = [
                {"params": self.backbone.parameters(), "lr": 1e-3},
                {"params": self.head.parameters(), "lr": 1e-2},
                {"params": self.convs.parameters(), "lr": 1e-2},
                {"params": self.batchnorms.parameters(), "lr": 1e-2},
            ]
        optimizer = torch.optim.Adam(params=params, momentum=0.9, lr=0.05)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=30, T_mult=2, eta_min=1e-5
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

    def get_datasets(self):
        return get_datasets(self.image_size)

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
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.image_size = image_size
        self.dropout = dropout
        self.model_ckpt = model_ckpt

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
        if merge_lora:
            # Merge adapters into base weights and save a full HF model
            merged = self.backbone.merge_and_unload()
            merged.save_pretrained(path)
        else:
            # Save only adapters (small); base ckpt is referenced by `model_ckpt`
            self.backbone.save_pretrained(os.path.join(path, "lora_adapters"))

    @classmethod
    def load_model(cls, path: str, model_ckpt: str = "facebook/dinov3-vitl16"):
        # processor = AutoImageProcessor.from_pretrained(path)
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

    def get_datasets(self):
        return get_datasets(self.image_size)