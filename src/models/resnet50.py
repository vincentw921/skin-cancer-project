import datasets.dataset as dataset

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models

from utils.scheduler import build_cosine_scheduler

class ResNet50Classifier(nn.Module):
    def __init__(self, num_classes: int, dropout_rate: float = 0.5):
        super().__init__()
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.model.fc.in_features, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    
    def save_model(self, path: str):
        torch.save(self.state_dict(), path)

    def load_model(self, path: str):
        self.load_state_dict(torch.load(path))
    
    def get_optimizer_scheduler(self) -> tuple[optim.Optimizer, optim.lr_scheduler._LRScheduler]:
        optimizer = optim.SGD(params=self.parameters(), momentum=0.9, weight_decay=0.0001)

        lr_scheduler = build_cosine_scheduler(optimizer, warmup_epochs=5, total_epochs=150, base_lr=0.001)
        return optimizer, lr_scheduler
    
    def get_train_parameters(self) -> dict:
        return {
            "batch_size": 64,
            "epochs": 100,
            "learning_rate": 1e-3,
            "ema_decay": 0.999,
            "image_size": 512
        }