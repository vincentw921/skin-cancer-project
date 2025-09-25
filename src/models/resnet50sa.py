from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.optim as optim

from torchvision import models

from utils.scheduler import build_cosine_scheduler

class SoftAttentionBlock(nn.Module):
    """
    Soft-attention module as in Datta et al. (2021):
      - K spatial maps from 1x1 conv
      - softmax over spatial HW
      - aggregate K maps -> alpha (B,1,H,W)
      - attended = x * alpha
      - concat [x, gamma * attended] along channels
      - 1x1 conv (+BN+ReLU) to project back to C

    Args:
        in_channels: C
        K: number of attention maps
        gamma_init: initial value for the learnable gamma (paper uses small > 0)
        use_avg: if True, average K maps; else sum (average is scale-stable)
        proj_bn: use BN after 1x1 projection
        proj_relu: use ReLU after 1x1 projection
    """
    def __init__(
        self,
        in_channels: int,
        K: int = 16,
        gamma_init: float = 0.01,
        use_avg: bool = True,
        proj_bn: bool = True,
        proj_relu: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.K = K
        self.use_avg = use_avg

        # Generate K spatial maps
        self.to_maps = nn.Conv2d(in_channels, K, kernel_size=1, bias=True)

        # Learnable scale
        self.gamma = nn.Parameter(torch.tensor(gamma_init, dtype=torch.float32))

        # Project [x, gamma * (alpha * x)] from 2C -> C
        layers = [nn.Conv2d(2 * in_channels, in_channels, kernel_size=1, bias=not proj_bn)]
        if proj_bn:
            layers.append(nn.BatchNorm2d(in_channels))
        if proj_relu:
            layers.append(nn.ReLU(inplace=True))
        self.proj = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # K maps
        maps = self.to_maps(x)                   # (B, K, H, W)
        maps = maps.flatten(2)                   # (B, K, HW)
        maps = F.softmax(maps, dim=-1)           # softmax over spatial positions
        maps = maps.unflatten(2, (H, W))         # (B, K, H, W)

        # Aggregate to a single spatial attention alpha
        if self.use_avg:
            alpha = maps.mean(dim=1, keepdim=True)   # (B,1,H,W)
        else:
            alpha = maps.sum(dim=1, keepdim=True)    # (B,1,H,W)

        # Attended features
        attended = alpha * x                         # (B,C,H,W)

        # Concatenate original and scaled-attended features
        y = torch.cat([x, self.gamma * attended], dim=1)  # (B,2C,H,W)

        # Project back to C
        out = self.proj(y)                           # (B,C,H,W)
        return out

class ResNet50WithSelfAttention(nn.Module):
    """
    ResNet50 with a soft-attention module before the final classifier.
    
    Args:
        weights: Pretrained weights for the ResNet50 backbone.
        dropout_rate: Dropout rate for the attention module.
    """
    def __init__(self, weights=models.ResNet50_Weights.IMAGENET1K_V1, num_classes=7, dropout_rate=0.5, freeze_backbone=False, image_size=512):
        super().__init__()
        self.backbone = models.resnet50(weights=weights)

        self.freeze_backbone = freeze_backbone
        # Freeze backbone if using pretrained weights
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        self.features = nn.Sequential(
            self.backbone.conv1,
            self.backbone.bn1,
            self.backbone.relu,
            self.backbone.maxpool,
            self.backbone.layer1,
            self.backbone.layer2,
            self.backbone.layer3,
            self.backbone.layer4,
        )
        self.att = nn.Sequential(
            SoftAttentionBlock(in_channels=2048, K=1),
            nn.Dropout(dropout_rate)
        )
        
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(2048, num_classes) # 7 classes for HAM10000

    def forward(self, x):
        # x = self._normalize(x, use_imagenet_stats=True)
        feat = self.features(x)           # B×2048×7×7
        feat = self.att(feat)             # apply soft-attention
        pooled = self.pool(feat).view(feat.size(0), -1)
        logits = self.fc(pooled)
        return logits
    
    def _normalize(self, x: torch.Tensor, use_imagenet_stats: bool = True) -> torch.Tensor:
        if use_imagenet_stats:
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        else:
            mean = torch.tensor([0.7635, 0.5461, 0.5705], device=x.device).view(1, 3, 1, 1)
            std = torch.tensor([0.0896, 0.1183, 0.1329], device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std
    
    def save_model(self, path: str):
        # Only save the trained attention module and classifier head
        torch.save({
            'att_state_dict': self.att.state_dict(),
            'fc_state_dict': self.fc.state_dict()
        }, path)

    def load_model(self, path: str):
        checkpoint = torch.load(path)
        self.att.load_state_dict(checkpoint['att_state_dict'])
        self.fc.load_state_dict(checkpoint['fc_state_dict'])
        
    def _assert_all_trainable_params_are_optimized(self, opts):
        covered = set()
        for opt in opts:
            for g in opt.param_groups:
                covered.update(map(id, g["params"]))
        for n, p in self.named_parameters():
            if p.requires_grad and id(p) not in covered:
                raise RuntimeError(f"Parameter not optimized: {n}")

    def get_optimizer_scheduler(self) -> tuple[optim.Optimizer, optim.lr_scheduler.LRScheduler]:
        """
        Returns optimizer and learning rate scheduler for training the attention module, classifier head, and optionally the backbone.
        """
        if (self.freeze_backbone):
            params = [
                {"params": self.fc.parameters(),            "lr": 1e-2, "weight_decay": 1e-4},
            ]
        else:
            params = [
            {"params": self.backbone.parameters(), "lr": 1e-3, "weight_decay": 1e-4},
            {"params": self.fc.parameters(),             "lr": 1e-2, "weight_decay": 1e-4},
        ]
        params.append({"params": self.att.parameters(), "lr": 1e-2, "weight_decay": 1e-4})
        optimizer = optim.SGD(params, momentum=0.9, nesterov=True, weight_decay=1e-4)

        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6, last_epoch=-1
        )
        self._assert_all_trainable_params_are_optimized([optimizer])
        return optimizer, scheduler

    def get_train_parameters(self) -> dict:
        return {
            "batch_size": 16,
            "epochs": 50,
            "ema_decay": 0.999,
            "image_size": 512
        }