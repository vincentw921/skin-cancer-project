# models/dinov2_vitb16.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import (
    AutoImageProcessor,
    Dinov2ForImageClassification,
    Dinov2Config,
)

def _resize_pos_embed_with_extras(pos_embed: torch.Tensor, new_grid_hw: tuple[int,int], num_extra_tokens: int) -> torch.Tensor:
    """
    pos_embed: (1, N, C) where N = num_extra_tokens + old_grid*old_grid
    new_grid_hw: (H_new, W_new) in number of patches
    num_extra_tokens: e.g. CLS + register tokens
    """
    # split extra tokens (CLS, registers) and patch tokens
    extra = pos_embed[:, :num_extra_tokens, :]                    # (1, E, C)
    patch = pos_embed[:, num_extra_tokens:, :]                    # (1, Np_old, C)

    C = patch.shape[-1]
    old_grid = int((patch.shape[1]) ** 0.5)
    patch = patch.reshape(1, old_grid, old_grid, C).permute(0, 3, 1, 2)  # (1, C, H, W)

    # bicubic interpolate to new grid
    patch = F.interpolate(patch, size=new_grid_hw, mode="bicubic", align_corners=False)  # (1, C, H_new, W_new)
    patch = patch.permute(0, 2, 3, 1).reshape(1, new_grid_hw[0]*new_grid_hw[1], C)      # (1, Np_new, C)

    return torch.cat([extra, patch], dim=1)  # (1, E + Np_new, C)

class DinoV2ViTB16Classifier(nn.Module):
    """
    Plug-and-play classifier around Hugging Face DINOv2 ViT-B/16.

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

        # Register normalization buffers (broadcastable over NCHW)
        mean = getattr(self.processor, "image_mean", [0.485, 0.456, 0.406])
        std = getattr(self.processor, "image_std", [0.229, 0.224, 0.225])
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

        if freeze_backbone:
            for name, p in self.model.named_parameters():
                if not name.startswith("classifier"):
                    p.requires_grad = False
        self.model.config.image_size = image_size
        self._interpolate_model_pos_embeddings_to_image_size(image_size)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Accepts x in [0,1] or [0,255]. Converts to normalized tensor expected by DINOv2.
        Preserves memory_format (channels_last if given by your engine).
        """
        # Make sure we operate in float32 before bf16 autocast does its thing
        if x.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            x = x.float()

        # If the data pipeline provides 0..255 byte images, scale to 0..1
        # (cheap heuristic that won't touch already-normalized tensors)
        if x.max() > 1.5:
            x = x / 255.0

        x = (x - self.mean) / self.std
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns raw logits (B, num_classes)
        """
        # Keep the memory format you set in the engine (channels_last) to be safe
        # x = self._normalize(x)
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
    
    def _interpolate_model_pos_embeddings_to_image_size(self, image_size: int):
        # 1) figure out patch grid at the *target* image size
        patch = getattr(self.model.config, "patch_size", None)
        if patch is None:
            # fallback: try to read from embeddings if config missing
            for n, m in self.model.named_modules():
                if hasattr(m, "patch_embeddings") and hasattr(m.patch_embeddings, "projection"):
                    # conv2d with stride = patch size
                    patch = m.patch_embeddings.projection.stride[0]
                    break
        assert patch is not None, "Could not infer ViT patch size"

        # NOTE: non-multiples are okay; we round to nearest grid (like HF does internally)
        H_new = W_new = int(round(image_size / patch))

        # 2) find the module that owns positional embeddings (name varies across models)
        pe_owner = None
        pe_name = None
        for n, m in self.model.named_modules():
            # common attribute names across ViT-like models
            if hasattr(m, "position_embeddings"):
                pe_owner, pe_name = m, "position_embeddings"
                break
            if hasattr(m, "pos_embed"):
                pe_owner, pe_name = m, "pos_embed"
                break
        assert pe_owner is not None, "Could not locate position embeddings in the model"

        pos_embed: torch.Tensor = getattr(pe_owner, pe_name)  # (1, N, C)
        N = pos_embed.shape[1]

        # 3) infer how many "extra" tokens (CLS + registers) are in front of patch tokens
        # try to read from config (DINOv2 often has register tokens)
        num_register_tokens = getattr(self.model.config, "num_register_tokens", 0)
        num_extra = 1 + int(num_register_tokens)  # 1 for CLS

        # sanity: if this guess is wrong, fall back to deriving from the old grid
        old_grid = int(round((N - num_extra) ** 0.5))
        if num_extra + old_grid * old_grid != N:
            # auto-derive a consistent split (prefer keeping at least the CLS token)
            for e in range(1, min(16, N)):  # try small numbers of extra tokens
                g = int(round((N - e) ** 0.5))
                if e + g*g == N:
                    num_extra = e
                    old_grid = g
                    break

        # 4) resize and set back
        with torch.no_grad():
            new_pe = _resize_pos_embed_with_extras(pos_embed, (H_new, W_new), num_extra_tokens=num_extra).to(pos_embed.dtype)
            # register as a parameter again
            setattr(pe_owner, pe_name, torch.nn.Parameter(new_pe))

class DinoV2ViTL16Classifier(DinoV2ViTB16Classifier):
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

        # Register normalization buffers (broadcastable over NCHW)
        mean = getattr(self.processor, "image_mean", [0.485, 0.456, 0.406])
        std = getattr(self.processor, "image_std", [0.229, 0.224, 0.225])
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

        if freeze_backbone:
            for name, p in self.model.named_parameters():
                if not name.startswith("classifier"):
                    p.requires_grad = False
        self.model.config.image_size = image_size
        self._interpolate_model_pos_embeddings_to_image_size(image_size)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Accepts x in [0,1] or [0,255]. Converts to normalized tensor expected by DINOv2.
        Preserves memory_format (channels_last if given by your engine).
        """
        # Make sure we operate in float32 before bf16 autocast does its thing
        if x.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            x = x.float()

        # If the data pipeline provides 0..255 byte images, scale to 0..1
        # (cheap heuristic that won't touch already-normalized tensors)
        if x.max() > 1.5:
            x = x / 255.0

        x = (x - self.mean) / self.std
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns raw logits (B, num_classes)
        """
        # Keep the memory format you set in the engine (channels_last) to be safe
        # x = self._normalize(x)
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
            "epochs": 200,
            "ema_decay": 0.99,
            "image_size": self.model.config.image_size,
        }
        return training_params
    
    def _interpolate_model_pos_embeddings_to_image_size(self, image_size: int):
        # 1) figure out patch grid at the *target* image size
        patch = getattr(self.model.config, "patch_size", None)
        if patch is None:
            # fallback: try to read from embeddings if config missing
            for n, m in self.model.named_modules():
                if hasattr(m, "patch_embeddings") and hasattr(m.patch_embeddings, "projection"):
                    # conv2d with stride = patch size
                    patch = m.patch_embeddings.projection.stride[0]
                    break
        assert patch is not None, "Could not infer ViT patch size"

        # NOTE: non-multiples are okay; we round to nearest grid (like HF does internally)
        H_new = W_new = int(round(image_size / patch))

        # 2) find the module that owns positional embeddings (name varies across models)
        pe_owner = None
        pe_name = None
        for n, m in self.model.named_modules():
            # common attribute names across ViT-like models
            if hasattr(m, "position_embeddings"):
                pe_owner, pe_name = m, "position_embeddings"
                break
            if hasattr(m, "pos_embed"):
                pe_owner, pe_name = m, "pos_embed"
                break
        assert pe_owner is not None, "Could not locate position embeddings in the model"

        pos_embed: torch.Tensor = getattr(pe_owner, pe_name)  # (1, N, C)
        N = pos_embed.shape[1]

        # 3) infer how many "extra" tokens (CLS + registers) are in front of patch tokens
        # try to read from config (DINOv2 often has register tokens)
        num_register_tokens = getattr(self.model.config, "num_register_tokens", 0)
        num_extra = 1 + int(num_register_tokens)  # 1 for CLS

        # sanity: if this guess is wrong, fall back to deriving from the old grid
        old_grid = int(round((N - num_extra) ** 0.5))
        if num_extra + old_grid * old_grid != N:
            # auto-derive a consistent split (prefer keeping at least the CLS token)
            for e in range(1, min(16, N)):  # try small numbers of extra tokens
                g = int(round((N - e) ** 0.5))
                if e + g*g == N:
                    num_extra = e
                    old_grid = g
                    break

        # 4) resize and set back
        with torch.no_grad():
            new_pe = _resize_pos_embed_with_extras(pos_embed, (H_new, W_new), num_extra_tokens=num_extra).to(pos_embed.dtype)
            # register as a parameter again
            setattr(pe_owner, pe_name, torch.nn.Parameter(new_pe))