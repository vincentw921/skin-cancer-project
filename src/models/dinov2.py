# models/dinov2_vitb16.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import (
    AutoImageProcessor,
    Dinov2ForImageClassification,
    Dinov2Config,
)

class DinoV2ViTB16Classifier(nn.Module):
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
        HF model id (e.g., 'facebook/dinov2-base', 'facebook/dinov2-large', or an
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
        model_ckpt: str = "facebook/dinov2-base",
        freeze_backbone: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.processor = AutoImageProcessor.from_pretrained(model_ckpt)

        # Build config with the correct label count
        config = Dinov2Config.from_pretrained(model_ckpt) if pretrained else Dinov2Config()
        config.num_labels = num_classes
        # Keep label maps simple; your engine uses indices
        config.id2label = {i: f"class_{i}" for i in range(num_classes)}
        config.label2id = {v: k for k, v in config.id2label.items()}

        if pretrained:
            base = Dinov2ForImageClassification.from_pretrained(model_ckpt, config=config, attn_implementation="sdpa")
        else:
            base = Dinov2ForImageClassification(config)

        # Replace classifier to match your dataset exactly
        if dropout and dropout > 0:
            base.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                base.classifier,
            )

        self.model = base

        if freeze_backbone:
            for name, p in self.model.named_parameters():
                if not name.startswith("classifier"):
                    p.requires_grad = False

        self.model.config.image_size = image_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns raw logits (B, num_classes)
        """
        outputs = self.model(pixel_values=x)
        return outputs.logits

    def save_model(self, path: str):
        """
        Save model and processor to a directory for later reloading with
        `DinoV2ViTB16Classifier.from_pretrained(path)`.
        """
        
        # Only save the trained classifier head + normalization stats
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)
    
    @classmethod
    def load_model(cls, path: str) -> "DinoV2ViTB16Classifier":
        """
        Load model and processor from a directory previously saved with
        `DinoV2ViTB16Classifier.save(path)`.
        """
        processor = AutoImageProcessor.from_pretrained(path)
        classifier = nn.Sequential(*list(Dinov2ForImageClassification.from_pretrained(path).classifier.children()))
        
        # Build a dummy config to get the correct number of classes
        config = Dinov2Config.from_pretrained(path)
        num_classes = config.num_labels

        model = cls(num_classes=num_classes, pretrained=False)
        model.processor = processor
        model.model.classifier = classifier

        return model
    
    def get_optimizer_scheduler(self):
        optimizer = torch.optim.SGD(params=self.model.parameters(), momentum=0.9, lr=0.001)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=30, T_mult=2, eta_min=1e-6, last_epoch=-1
        )
        return optimizer, lr_scheduler
    
    def get_train_parameters(self):
        training_params = {
            "batch_size": 16,
            "epochs": 250,
            "ema_decay": 0.99,
            "image_size": self.model.config.image_size,
        }
        return training_params

class DinoV2ViTL16Classifier(nn.Module):
    """
    Plug-and-play classifier around Hugging Face DINOv2 ViT-L/16.

    - Expects input: float tensor of shape (B, 3, H, W), range either [0,1] or [0,255].
    - Internally applies ImageNet-style normalization using the checkpoint's processor stats.
    - Returns raw logits of shape (B, num_classes).

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    pretrained : bool
        Load pretrained DINOv2 backbone weights.
    model_ckpt : str
        HF model id (e.g. 'facebook/dinov2-large', or an
        ImageNet1k-head variant if you want to start from a pretrained head).
    dropout : float
        Extra dropout before the final classifier head.
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        pretrained: bool = True,
        model_ckpt: str = "facebook/dinov2-large",
        dropout: float = 0.0,
        unfreeze_layers: int = 8, # unfreeze last N layers
    ):
        super().__init__()

        # Get processor to pick up the correct normalization stats
        # (mean/std sometimes differ across checkpoints).
        self.processor = AutoImageProcessor.from_pretrained(model_ckpt)

        # Build config with the correct label count
        config = Dinov2Config.from_pretrained(model_ckpt) if pretrained else Dinov2Config()
        config.num_labels = num_classes
        # Keep label maps simple; your engine uses indices
        config.id2label = {i: f"class_{i}" for i in range(num_classes)}
        config.label2id = {v: k for k, v in config.id2label.items()}

        if pretrained:
            base = Dinov2ForImageClassification.from_pretrained(model_ckpt, config=config, attn_implementation="sdpa")
        else:
            base = Dinov2ForImageClassification(config)

        # Replace classifier to match your dataset exactly
        if dropout and dropout > 0:
            base.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                base.classifier,
            )

        self.model = base
        
        # Unfreeze last n layers
        for i, (name, p) in enumerate(self.model.named_parameters()):
            if i < (len(list(self.model.named_parameters())) - unfreeze_layers): # unfreeze last N layers
                p.requires_grad = False

        self.model.config.image_size = image_size
        # If image size is not a multiple of 14, we need to resize the positional embeddings
        if (image_size % 14 != 0):
            print(f"[WARNING] Reseting positional embeddings to image size {image_size}, which is not a multiple of 14. This may degrade performance.")
            self._interpolate_model_pos_embeddings_to_image_size(image_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns raw logits (B, num_classes)
        """
        # Keep the memory format you set in the engine (channels_last) to be safe
        outputs = self.model(pixel_values=x)
        return outputs.logits

    def save_model(self, path: str):
        """
        Save model and processor to a directory for later reloading with
        `DinoV2ViTB16Classifier.from_pretrained(path)`.
        """
        
        # Only save the trained classifier head + normalization stats
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)
    
    @classmethod
    def load_model(cls, path: str) -> "DinoV2ViTB16Classifier":
        """
        Load model and processor from a directory previously saved with
        `DinoV2ViTB16Classifier.save(path)`.
        """
        processor = AutoImageProcessor.from_pretrained(path)
        classifier = nn.Sequential(*list(Dinov2ForImageClassification.from_pretrained(path).classifier.children()))
        
        # Build a dummy config to get the correct number of classes
        config = Dinov2Config.from_pretrained(path)
        num_classes = config.num_labels

        model = cls(num_classes=num_classes, pretrained=False)
        model.processor = processor
        model.model.classifier = classifier

        return model
    
    def get_optimizer_scheduler(self):
        optimizer = torch.optim.SGD(params=self.model.parameters(), momentum=0.9, lr=0.001)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=30, T_mult=2, eta_min=1e-6, last_epoch=-1
        )
        return optimizer, lr_scheduler
    
    def get_train_parameters(self):
        training_params = {
            "batch_size": 4,
            "epochs": 200,
            "ema_decay": 0.99,
            "image_size": self.model.config.image_size,
            "accumulate_steps": 4, # to simulate batch size 16 on 4GB GPUs
        }
        return training_params