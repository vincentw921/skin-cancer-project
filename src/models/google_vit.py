# models/dinov3_vitb16.py
import os

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.utils.data import WeightedRandomSampler

from einops import rearrange

from PIL import Image

from transformers import ViTFeatureExtractor, AutoImageProcessor, ViTForImageClassification, ViTConfig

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
        transforms.ColorJitter(brightness=0.2, contrast=0.02, saturation=0.02, hue=0.001),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        # transforms.RandomErasing(p=0.5, scale=(0.05, 0.10), ratio=(0.5, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.7635, 0.5461, 0.5705], 
                            std=[0.0896, 0.1183, 0.1329]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.7635, 0.5461, 0.5705], 
                            std=[0.0896, 0.1183, 0.1329]),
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

"""
ViTForImageClassification(
  (vit): ViTModel(
    (embeddings): ViTEmbeddings(
      (patch_embeddings): ViTPatchEmbeddings(
        (projection): Conv2d(3, 768, kernel_size=(32, 32), stride=(32, 32))
      )
      (dropout): Dropout(p=0.0, inplace=False)
    )
    (encoder): ViTEncoder(
      (layer): ModuleList(
        (0-11): 12 x ViTLayer(
          (attention): ViTAttention(
            (attention): ViTSelfAttention(
              (query): Linear(in_features=768, out_features=768, bias=True)
              (key): Linear(in_features=768, out_features=768, bias=True)
              (value): Linear(in_features=768, out_features=768, bias=True)
            )
            (output): ViTSelfOutput(
              (dense): Linear(in_features=768, out_features=768, bias=True)
              (dropout): Dropout(p=0.0, inplace=False)
            )
          )
          (intermediate): ViTIntermediate(
            (dense): Linear(in_features=768, out_features=3072, bias=True)
            (intermediate_act_fn): GELUActivation()
          )
          (output): ViTOutput(
            (dense): Linear(in_features=3072, out_features=768, bias=True)
            (dropout): Dropout(p=0.0, inplace=False)
          )
          (layernorm_before): LayerNorm((768,), eps=1e-12, elementwise_affine=True)
          (layernorm_after): LayerNorm((768,), eps=1e-12, elementwise_affine=True)
        )
      )
    )
    (layernorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True)
  )
  (classifier): Linear(in_features=768, out_features=1000, bias=True)
)
"""

class PatchVIT(nn.Module):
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
    dropout : float
        Extra dropout before the final classifier head.
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        model_ckpt: str = 'google/vit-base-patch32-384',
        patch_size: int = 32,
        pool: str = 'cls',
        dropout: float = 0.0,
    ):
        super().__init__()
        
        # Image size must be divisible by patch_size (conv embedding)
        assert image_size % patch_size == 0
        
        self.num_classes = num_classes
        self.image_size = image_size
        self.dropout = dropout
        self.model_ckpt = model_ckpt
        
        self.height = image_size // patch_size
        self.width = image_size // patch_size
        
        self.pool = pool
        
        config = ViTConfig.from_pretrained(model_ckpt)
        
        self.processor = AutoImageProcessor.from_pretrained(model_ckpt)
        
        # backbone = ViTForImageClassification.from_pretrained(model_ckpt)
        backbone = ViTForImageClassification(config)

        backbone.config.image_size = image_size
        self.backbone = backbone
        
        print(self.backbone)
        
        # DWConv
        dim = 768 # ViT base hidden dimension
        self.gelu = nn.GELU()
        self.convs = nn.ModuleList()
        self.batchnorms = nn.ModuleList()
        
        for _ in range(len(self.backbone.vit.encoder.layer)):
            self.convs.append(nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1, groups=dim))
            self.batchnorms.append(nn.BatchNorm2d(dim))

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
        # x = self.processor(images=x, return_tensors="pt").pixel_values.to(self.device)  # (B, 3, H, W)
        vit = self.backbone.vit
        
        # Positional Embeddings
        hidden_states = vit.embeddings(x, interpolate_pos_encoding=True)   # (B, 1 + N, D)

        num_patch_tokens = self.height * self.width
        # 32 * 32 = 1024
        num_embeds = hidden_states.shape[1] - num_patch_tokens # Additional tokens?

        for i, layer in enumerate(self.backbone.vit.encoder.layer):
            
            shortcut = hidden_states[:, num_embeds:, :]
            shortcut = rearrange(shortcut, 'b (h w) d -> b d h w', h=self.height, w=self.width)
            shortcut = self.gelu(shortcut)
            shortcut = self.batchnorms[i](shortcut)
            shortcut = self.convs[i](shortcut)
            shortcut = rearrange(shortcut, 'b d h w -> b (h w) d')
            
            cls_tokens = torch.zeros(shortcut.shape[0], num_embeds, shortcut.shape[2], device=shortcut.device)
            shortcut = torch.cat((cls_tokens, shortcut), dim=1)

            hidden_states = layer(hidden_states)
            hidden_states = shortcut + hidden_states
            
        out = vit.layernorm(hidden_states)  # (B, 1 + N, D)
        
        if self.pool == "mean":
            feats = out[:, num_embeds:, :].mean(dim=1)
        else:
            feats = out[:, 0, :]   # CLS
        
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
            "dropout": self.dropout,
            "pool": self.pool,
            "model_ckpt": self.model_ckpt,
        }
        torch.save(meta, os.path.join(path, "meta.pt"))
        
    @classmethod
    def load_model(cls, path: str) -> "PatchVIT":
        meta = torch.load(os.path.join(path, "meta.pt"), map_location="cpu")

        model = cls(
            num_classes=meta["num_classes"],
            image_size=meta["image_size"],
            model_ckpt=meta["model_ckpt"],
            pool=meta["pool"],
            dropout=meta["dropout"],
        )

        # model.processor = AutoImageProcessor.from_pretrained(path)
        model.backbone = ViTForImageClassification.from_pretrained(path)
        
        dwconv_sd = torch.load(os.path.join(path, "DWConv.pt"), map_location="cpu")
        model.convs.load_state_dict(dwconv_sd["convs"])
        model.batchnorms.load_state_dict(dwconv_sd["batchnorms"])

        head_sd = torch.load(os.path.join(path, "head.pt"), map_location="cpu")
        model.head.load_state_dict(head_sd)

        return model
    
    def get_optimizer_scheduler(self):
        # params = [
        #     {"params": self.backbone.vit.parameters(), "lr": 5e-4},
        #     {"params": self.head.parameters(), "lr": 1e-3},
        #     {"params": self.convs.parameters(), "lr": 1e-4},
        #     {"params": self.batchnorms.parameters(), "lr": 1e-4},
        # ]
        # optimizer = torch.optim.Adam(params=params)
        params = [
            {"params": self.backbone.vit.parameters(), "lr": 1e-5},
            {"params": self.head.parameters(), "lr": 1e-4},
            {"params": self.convs.parameters(), "lr": 5e-5},
            {"params": self.batchnorms.parameters(), "lr": 5e-5},
        ]

        optimizer = torch.optim.AdamW(params, weight_decay=0.05)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=30, T_mult=2, eta_min=1e-5
        )
        return optimizer, lr_scheduler
    
    def get_train_parameters(self):
        training_params = {
            "batch_size": 16,
            "epochs": 500,
            "ema_decay": 0.999,
            "image_size": self.image_size,
        }
        return training_params

    def get_datasets(self):
        return get_datasets(self.image_size)