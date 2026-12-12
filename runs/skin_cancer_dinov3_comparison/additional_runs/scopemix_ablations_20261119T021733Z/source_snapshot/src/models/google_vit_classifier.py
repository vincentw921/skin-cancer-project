# models/google_vit_classifier.py
import os

import torch
import torch.nn as nn

from transformers import ViTConfig, ViTModel

from models.lora import apply_lora_to_qv, lora_state_dict, load_lora_state_dict
from models.adapters import DEFAULT_DW_CONFIG, build_adapters, resolve_dw_config


class GoogleViTClassifier(nn.Module):
    """
    Plug-and-play classifier around Hugging Face's plain ViT (`google/vit-*`
    checkpoints, e.g. `google/vit-base-patch16-224`, `google/vit-large-patch16-224`).
    Structurally the same wrapper as `dinov3.DinoV3ViTB16Classifier` --
    frozen backbone, optional per-layer `DWConvAdapter`, optional LoRA on
    Q/V -- adapted to plain ViT's module layout (`backbone.layers` instead
    of DINOv3's `backbone.model.layer`, learned absolute position
    embeddings interpolated to `image_size` instead of DINOv3's
    resolution-agnostic RoPE).

    - Expects input: float tensor of shape (B, 3, H, W), range either [0,1] or [0,255].
    - Returns raw logits of shape (B, num_classes).

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    image_size : int
        Input resolution. Since ViT uses learned absolute position embeddings sized
        for the checkpoint's native resolution, embeddings are computed with
        `interpolate_pos_encoding=True` so any `image_size` works, not just the
        checkpoint's native one.
    model_ckpt : str
        HF model id, e.g. 'google/vit-base-patch16-224' or 'google/vit-large-patch16-224'.
    dropout : float
        Extra dropout before the final classifier head.
    use_dw : bool
        If True, adds a `DWConvAdapter` (see `models.adapters`) injected into the patch
        tokens after every backbone block except the last, scaled by a learned
        per-layer coefficient, and `forward` drives the backbone layer-by-layer to
        apply it. The last block is skipped because its adapter output would sit
        downstream of every attention layer that could mix it into the CLS token the
        head reads, and the final LayerNorm doesn't mix across token positions -- so
        it can never affect the output (same reasoning, and same fix, as
        `dinov3.DinoV3ViTB16Classifier`). If False, no DW-conv adapter parameters are
        created.
    dw_config : dict, optional
        Bundles every DW-conv-adapter knob; only used when `use_dw` is True. Any key
        left out of the dict falls back to `DEFAULT_DW_CONFIG`'s value. See
        `models.dinov3.DinoV3ViTB16Classifier`'s docstring for the meaning of each key
        (identical set, since both share `DWConvAdapter`).
    lora_rank : int
        Rank of a LoRA adapter applied to the Q and V projections of every backbone
        transformer block. If 0, LoRA is skipped. If > 0, the backbone is frozen
        before the LoRA adapters are attached, so only the LoRA weights (plus the
        DW-conv adapters, if enabled, and the head) are trained.
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        model_ckpt: str = "google/vit-base-patch16-224",
        dropout: float = 0.0,
        use_dw: bool = False,
        dw_config: dict = None,
        lora_rank: int = 0,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.image_size = image_size
        self.dropout = dropout
        self.model_ckpt = model_ckpt
        self.use_dw = use_dw
        self.dw_config = resolve_dw_config(dw_config)
        self.lora_rank = lora_rank

        config = ViTConfig.from_pretrained(
            model_ckpt,
            num_labels=num_classes,
            id2label={i: f"class_{i}" for i in range(num_classes)},
            label2id={f"class_{i}": i for i in range(num_classes)},
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
        )

        backbone = ViTModel.from_pretrained(model_ckpt, config=config, add_pooling_layer=False)
        backbone.config.image_size = image_size
        self.backbone = backbone

        assert image_size % backbone.config.patch_size == 0
        self.height = image_size // backbone.config.patch_size
        self.width = image_size // backbone.config.patch_size

        # DW-conv and/or LoRA adapters all fine-tune a frozen backbone
        if use_dw or lora_rank > 0:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # LoRA adapters on Q/V projections
        if lora_rank > 0:
            apply_lora_to_qv(self._backbone_layers(), lora_rank)

        # DWConv adapters, one per backbone block
        if use_dw:
            dim = backbone.config.hidden_size
            num_layers = len(self._backbone_layers())
            # The final block's patch-only adapter cannot affect the CLS
            # token. Keep the same useful insertion points in all three modes.
            # Isolate adapter initialization so changing the number of
            # filters does not change head initialization or the data RNG.
            with torch.random.fork_rng(devices=[]):
                self.adapters = build_adapters(
                    [(dim, self.height, self.width)] * (num_layers - 1), self.dw_config,
                )
            self.adapter_scales = nn.Parameter(torch.full((len(self.adapters),), 1e-4))

        # Create classifier head
        hidden = backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )

    @property
    def device(self):
        return next(self.backbone.parameters()).device

    def _backbone_layers(self):
        return self.backbone.layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns raw logits (B, num_classes)
        """
        if self.use_dw:
            return self._forward_adapted(x)

        out = self.backbone(pixel_values=x, interpolate_pos_encoding=True)
        feats = out.last_hidden_state[:, 0, :]  # CLS token
        return self.head(feats)  # (B, num_classes)

    def _forward_adapted(self, x: torch.Tensor) -> torch.Tensor:
        hidden_states = self.backbone.embeddings(x, interpolate_pos_encoding=True)

        patch_count = self.height * self.width
        num_prefix = hidden_states.shape[1] - patch_count  # 1 (CLS) for plain ViT
        num_layers = len(self._backbone_layers())

        for i, layer in enumerate(self._backbone_layers()):
            # No adapter is built for the last layer (see __init__) since its
            # output could never reach the CLS-token pooled output anyway.
            apply_adapter = self.use_dw and i < num_layers - 1

            if apply_adapter:
                adapter = hidden_states[:, num_prefix:, :]
                batch_size, _, hidden_size = adapter.shape
                adapter = adapter.transpose(1, 2).reshape(batch_size, hidden_size, self.height, self.width)
                adapter = self.adapters[i](adapter)
                adapter = adapter.reshape(batch_size, hidden_size, patch_count).transpose(1, 2)
                adapter = adapter * self.adapter_scales[i]

            hidden_states = layer(hidden_states)

            if apply_adapter:
                extra_tokens = hidden_states[:, :num_prefix, :]
                patch_tokens = hidden_states[:, num_prefix:, :] + adapter
                hidden_states = torch.cat((extra_tokens, patch_tokens), dim=1)

        sequence_output = self.backbone.layernorm(hidden_states)
        pooler_output = sequence_output[:, 0, :]
        return self.head(pooler_output)  # (B, num_classes)

    def save_model(self, path: str):
        os.makedirs(path, exist_ok=True)

        self.backbone.save_pretrained(path)

        if self.lora_rank > 0:
            torch.save(lora_state_dict(self.backbone), os.path.join(path, "lora.pt"))

        if self.use_dw:
            torch.save(
                {
                    "adapters": self.adapters.state_dict(),
                    "adapter_scales": self.adapter_scales.detach().cpu(),
                },
                os.path.join(path, "DWConv.pt"),
            )

        torch.save(self.head.state_dict(), os.path.join(path, "head.pt"))

        meta = {
            "num_classes": self.num_classes,
            "image_size": self.image_size,
            "dropout": self.dropout,
            "model_ckpt": self.model_ckpt,
            "use_dw": self.use_dw,
            "dw_config": self.dw_config,
            "lora_rank": self.lora_rank,
        }
        torch.save(meta, os.path.join(path, "meta.pt"))

    @classmethod
    def load_model(cls, path: str) -> "GoogleViTClassifier":
        meta = torch.load(os.path.join(path, "meta.pt"), map_location="cpu")

        model = cls(
            num_classes=meta["num_classes"],
            image_size=meta["image_size"],
            model_ckpt=meta["model_ckpt"],
            dropout=meta["dropout"],
            use_dw=meta.get("use_dw", False),
            dw_config=meta.get("dw_config"),
            lora_rank=meta.get("lora_rank", 0),
        )

        if model.lora_rank > 0:
            lora_sd = torch.load(os.path.join(path, "lora.pt"), map_location="cpu")
            load_lora_state_dict(model.backbone, lora_sd)
        else:
            model.backbone = ViTModel.from_pretrained(path, add_pooling_layer=False)

        if model.use_dw:
            dwconv_sd = torch.load(os.path.join(path, "DWConv.pt"), map_location="cpu")
            model.adapters.load_state_dict(dwconv_sd["adapters"])
            model.adapter_scales.data.copy_(dwconv_sd["adapter_scales"])

        head_sd = torch.load(os.path.join(path, "head.pt"), map_location="cpu")
        model.head.load_state_dict(head_sd)

        return model
