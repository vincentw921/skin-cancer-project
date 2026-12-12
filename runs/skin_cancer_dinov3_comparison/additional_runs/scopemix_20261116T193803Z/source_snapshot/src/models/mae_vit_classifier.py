# models/mae_vit_classifier.py
import timm
import torch
import torch.nn as nn

from models.adapters import DEFAULT_DW_CONFIG, build_adapters, resolve_dw_config
from models.lora import apply_lora_to_fused_qv


class MAEViTClassifier(nn.Module):
    """
    Plug-and-play classifier around `timm`-hosted MAE-pretrained ViT
    checkpoints (`timm/vit_base_patch16_224.mae`, `timm/vit_large_patch16_224.mae`).

    Unlike `google_vit_classifier.GoogleViTClassifier` / `deit_classifier.DeiTClassifier`
    (both `transformers.ViTModel`) and `swinv2_classifier.SwinV2Classifier`
    (`transformers.Swinv2Model`), these checkpoints are stored in `timm`'s own
    weight/config format on the HF Hub (`config.json` has a timm-style
    `architecture`/`pretrained_cfg` schema, not a `transformers`-compatible
    `model_type`/`architectures`), so they're loaded via `timm.create_model`
    instead of `transformers.AutoModel`. Architecturally it's still a plain,
    CLS-token ViT: `patch_embed` -> `cls_token`+`pos_embed` -> `blocks`
    (`nn.Sequential` of standard pre-norm transformer blocks) -> final
    `norm`, with the same "drop the last layer's adapter" reasoning as the
    other CLS-token classifiers (see `GoogleViTClassifier`'s docstring).

    - Expects input: float tensor of shape (B, 3, H, W), range either [0,1] or [0,255].
    - Returns raw logits of shape (B, num_classes).

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    image_size : int
        Input resolution. Defaults to 224, these checkpoints' native/fixed
        resolution (`pretrained_cfg.fixed_input_size=True`). The backbone is
        built with `dynamic_img_size=True` so other resolutions still work
        (position embeddings get interpolated), but haven't been exercised
        here.
    model_ckpt : str
        HF Hub repo id *without* the `timm`-specific `hf-hub:` prefix (that
        prefix is added internally before calling `timm.create_model`), e.g.
        'timm/vit_base_patch16_224.mae' or 'timm/vit_large_patch16_224.mae'.
    dropout : float
        Extra dropout before the final classifier head.
    use_dw : bool
        If True, adds a `DWConvAdapter` injected into the patch tokens after
        every backbone block except the last (dead-weight reasoning as
        above). If False, no DW-conv adapter parameters are created.
    dw_config : dict, optional
        Bundles every DW-conv-adapter knob; only used when `use_dw` is True.
        Any key left out of the dict falls back to `DEFAULT_DW_CONFIG`'s
        value. See `models.dinov3.DinoV3ViTB16Classifier`'s docstring for
        the meaning of each key.
    lora_rank : int
        Rank of a LoRA adapter applied to the Q and V slices of every
        fused-qkv attention projection. If 0, LoRA is skipped. If > 0, the
        backbone is frozen before the LoRA adapters are attached.
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        model_ckpt: str = "timm/vit_base_patch16_224.mae",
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

        backbone = timm.create_model(
            f"hf-hub:{model_ckpt}",
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True,
        )
        self.backbone = backbone

        patch_size = backbone.patch_embed.patch_size[0]
        assert image_size % patch_size == 0
        self.height = image_size // patch_size
        self.width = image_size // patch_size

        if use_dw or lora_rank > 0:
            for param in self.backbone.parameters():
                param.requires_grad = False

        if lora_rank > 0:
            apply_lora_to_fused_qv(self._backbone_layers(), lora_rank)

        if use_dw:
            dim = backbone.num_features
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

        hidden = backbone.num_features
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )

    @property
    def device(self):
        return next(self.backbone.parameters()).device

    def _backbone_layers(self):
        return self.backbone.blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns raw logits (B, num_classes)
        """
        if self.use_dw:
            return self._forward_adapted(x)

        feats = self.backbone(x)  # (B, hidden) -- pooled CLS token, since num_classes=0
        return self.head(feats)

    def _forward_adapted(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)

        patch_count = self.height * self.width
        num_prefix = x.shape[1] - patch_count  # 1 (CLS) for this backbone
        num_layers = len(self._backbone_layers())

        for i, layer in enumerate(self._backbone_layers()):
            apply_adapter = self.use_dw and i < num_layers - 1

            if apply_adapter:
                adapter = x[:, num_prefix:, :]
                batch_size, _, hidden_size = adapter.shape
                adapter = adapter.transpose(1, 2).reshape(batch_size, hidden_size, self.height, self.width)
                adapter = self.adapters[i](adapter)
                adapter = adapter.reshape(batch_size, hidden_size, patch_count).transpose(1, 2)
                adapter = adapter * self.adapter_scales[i]

            x = layer(x)

            if apply_adapter:
                extra_tokens = x[:, :num_prefix, :]
                patch_tokens = x[:, num_prefix:, :] + adapter
                x = torch.cat((extra_tokens, patch_tokens), dim=1)

        sequence_output = self.backbone.norm(x)
        pooler_output = sequence_output[:, 0, :]
        return self.head(pooler_output)
