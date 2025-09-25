# models/dinov3_vitb16.py

import torch
import torch.nn as nn

from transformers import (
    AutoImageProcessor,
    AutoModel
)

class DinoV3ViTB16Classifier(nn.Module):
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
        model_ckpt: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
        freeze_backbone: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()

        # Get processor to pick up the correct normalization stats
        # (mean/std sometimes differ across checkpoints).
        self.processor = AutoImageProcessor.from_pretrained(model_ckpt)

        if pretrained:
            base = AutoModel.from_pretrained(model_ckpt, config=config, dtype=torch.float16, attn_implementation="sdpa")
        else:
            base = AutoModel(config)

        self.model = base