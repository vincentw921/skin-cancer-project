import datasets.dataset as dataset

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import models

import timm

class TorchVisionViTClassifier(nn.Module):
    def __init__(self, num_classes: int = 7, dropout: float = 0.5):
        super(TorchVisionViTClassifier, self).__init__()
        self.vit = models.vit_l_16(weights=models.ViT_L_16_Weights.IMAGENET1K_V1)

        # Freeze all parameters
        for param in self.vit.parameters():
            param.requires_grad = False
        
        # Unfreeze the final layer and the positional embeddings
        for param in self.vit.heads[0].parameters():
            param.requires_grad = True
        # self.vit.encoder.pos_embedding.requires_grad = True

        num_ftrs = self.vit.heads[0].in_features
        self.vit.heads[0] = nn.Linear(num_ftrs, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.vit(x)
        x = self.dropout(x)
        return x

    def save_model(self, path: str):
        # Save final layer and positional embeddings, don't save the whole model
        torch.save(
            {
                "head": self.vit.heads[0].state_dict()
            },
            path,
        )

    def load_model(self, path: str):
        self.vit.heads[0].load_state_dict(torch.load(path)["head"])
        
    def get_optimizer_scheduler(self) -> tuple[optim.Optimizer, optim.lr_scheduler._LRScheduler]:
        optimizer = optim.SGD(params=self.vit.parameters(), momentum=0.9, lr=0.001)
        # batch_size = 16
        # optimizer = optim.AdamW(params=self.vit.parameters(), lr=5e-4 * (batch_size / 512), betas=(0.9, 0.999), eps=1e-8)

        lr_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=30, T_mult=2, eta_min=1e-6, last_epoch=-1
        )

        return optimizer, lr_scheduler
    
    def get_train_parameters(self) -> dict:
        return {
            "batch_size": 16,
            "epochs": 200,
            "ema_decay": 0.999,
            "image_size": 224,
        }