# models/dinov3_vitb16.py
import torch
import torch.nn as nn

from transformers import (
    AutoConfig,
    AutoModel
)

from models.lora import apply_lora_to_qv
from models.adapters import DEFAULT_DW_CONFIG, build_adapters, resolve_dw_config


class DinoV3ViTB16Classifier(nn.Module):
    """
    Plug-and-play classifier around Hugging Face DINOv3 ViT.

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
    use_dw : bool
        If True, adds a depthwise-conv adapter (gelu -> norm -> depthwise conv,
        scaled by a learned per-layer coefficient) injected into the patch tokens
        using the selected adapter_placement. In the default parallel placement,
        the branch is added after every backbone block except the last. That last
        block is skipped because
        its adapter output would sit downstream of every attention layer that
        could mix it into the CLS token the head reads, and the final LayerNorm
        doesn't mix across token positions -- so it can never affect the
        output; omitting it keeps that adapter budget from being trained as
        dead weight. If False, no DW-conv adapter parameters are created. The
        adapter itself can be extended along several independent axes, configured
        via `dw_config` below.
    dw_config : dict, optional
        Bundles every DW-conv-adapter knob; only used when `use_dw` is True.
        Any key left out of the dict falls back to `DEFAULT_DW_CONFIG`'s value.
        Keys:
          - norm_type (str, default "batch"): normalization used inside each
            adapter block: "batch", "instance", "group" (GroupNorm with a
            learned per-channel affine), "layer", or "none".
          - pointwise_mix (bool, default True): if True, the depthwise conv's
            output is mixed by a learned 1x1 conv. If False, that mixing step
            is skipped and the depthwise conv's output is used directly.
          - pointwise_mix_mode (str, default "grouped"): only relevant when
            `pointwise_mix` is True. "grouped" mixes via a grouped 1x1 conv
            (see `pointwise_mix_groups`). "low_rank" mixes via a LoRA-style
            D -> r -> D bottleneck (see `pointwise_mix_rank`) instead,
            factoring the DxD mixing matrix as a rank-r product.
          - pointwise_mix_groups (int, default 8): only relevant when
            `pointwise_mix_mode == "grouped"`. Number of groups for the 1x1
            mixing conv; using more than 1 group turns it into a grouped
            pointwise conv, reducing its parameter count relative to a full
            1x1 mix.
          - pointwise_mix_rank (int, default 8): only relevant when
            `pointwise_mix_mode == "low_rank"`. Bottleneck rank `r` of the
            D -> r -> D low-rank pointwise mix.
          - channel_shuffle (bool, default False): if True, shuffles
            channels across `pointwise_mix_groups` groups right after the
            grouped 1x1 mix, so a later layer's grouped conv can see
            channels this layer's groups kept isolated. Zero added
            parameters; requires `pointwise_mix=True` and
            `pointwise_mix_mode == "grouped"`.
          - kernel_size (int, default 3): kernel size of the depthwise-conv
            branch.
          - kernel_sizes (list, optional): parallel depthwise kernel sizes,
            averaged before pointwise mixing; overrides kernel_size.
          - spatial_gating (bool, default False): if True, adds a lightweight
            spatial gate (1x1 conv -> sigmoid) to each adapter that reweights
            its output before it's scaled and added to the residual stream.
          - adapter_mode (str, default "independent"): independent filter
            banks, "shared" filters across equal-width layers, or
            "shared_modulated" filters with per-layer input scale/shift.
            All modes retain separate normalization and residual scales.
          - groupnorm_groups (int, default 8): number of groups used when
            `norm_type == "group"`.
          - norm_position (str, default "pre"): where `norm_type` sits
            relative to the depthwise conv: "pre" normalizes the adapter's
            input before the conv, "post" normalizes the (optionally
            pointwise-mixed) conv output before the spatial gate is applied.
            See `DWConvAdapter` for the exact ordering.
    lora_rank : int
        Rank of a LoRA adapter applied to the Q and V projections of every backbone
        transformer block. If 0, LoRA is skipped. If > 0, the backbone is frozen
        before the LoRA adapters are attached, so only the LoRA weights (plus the
        DW-conv adapters, if enabled, and the head) are trained.
    adapter_placement : str
        "parallel" preserves the original branch around each block except the
        last. "pre_block" adds the patch correction before every block, letting
        all sites affect CLS through the following attention operation.
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        model_ckpt: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        dropout: float = 0.0,
        use_dw: bool = False,
        dw_config: dict = None,
        lora_rank: int = 0,
        adapter_placement: str = "parallel",
        adapter_scale_mode: str = "scalar",
        adapter_scale_init: float = 1e-4,
    ):
        super().__init__()

        # Image size must be divisible by 16 (conv embedding)
        assert image_size % 16 == 0

        self.num_classes = num_classes
        self.image_size = image_size
        self.dropout = dropout
        self.model_ckpt = model_ckpt
        self.use_dw = use_dw
        self.dw_config = resolve_dw_config(dw_config)
        self.lora_rank = lora_rank
        if adapter_placement not in ("parallel", "pre_block"):
            raise ValueError(f"Unknown adapter_placement: {adapter_placement!r}")
        if not use_dw and adapter_placement != "parallel":
            raise ValueError("pre_block placement requires use_dw=True")
        self.adapter_placement = adapter_placement
        if adapter_scale_mode not in ("scalar", "channel"):
            raise ValueError("adapter_scale_mode must be scalar or channel")
        if not use_dw and adapter_scale_mode != "scalar":
            raise ValueError("Channelwise adapter scales require use_dw=True")
        self.adapter_scale_mode = adapter_scale_mode
        import math
        if not math.isfinite(adapter_scale_init) or adapter_scale_init <= 0:
            raise ValueError("adapter_scale_init must be finite and positive")
        self.adapter_scale_init = float(adapter_scale_init)

        self.height = image_size // 16
        self.width = image_size // 16
        
        # Build config with the correct label count
        config = AutoConfig.from_pretrained(
            model_ckpt,
            num_labels=num_classes,
            id2label={i: f"class_{i}" for i in range(num_classes)},
            label2id={f"class_{i}": i for i in range(num_classes)},
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
        )


        backbone = AutoModel.from_pretrained(
            model_ckpt,
            config=config,
            dtype=torch.float32,
            # attn_implementation="eager" # Only change for testing
            attn_implementation="sdpa",
        )

        backbone.config.image_size = image_size
        self.backbone = backbone

        # print(self.backbone)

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
            # Pre-block corrections can affect CLS at every layer. Parallel
            # corrections need a later attention layer to reach CLS.
            num_adapters = num_layers if adapter_placement == "pre_block" else num_layers - 1
            # Isolate adapter initialization so changing the number of
            # filters does not change head initialization or the data RNG.
            with torch.random.fork_rng(devices=[]):
                self.adapters = build_adapters(
                    [(dim, self.height, self.width)] * num_adapters, self.dw_config,
                )
            scale_shape = (len(self.adapters), dim) if adapter_scale_mode == "channel" else (len(self.adapters),)
            self.adapter_scales = nn.Parameter(torch.full(scale_shape, self.adapter_scale_init))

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
        if hasattr(self.backbone, "model"):
            return self.backbone.model.layer
        return self.backbone.layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns raw logits (B, num_classes)
        """
        if self.use_dw:
            return self._forward_adapted(x)

        out = self.backbone(pixel_values=x)
        feats = out.pooler_output  # (B, hidden)
        return self.head(feats)  # (B, num_classes)

    def _forward_adapted(self, x: torch.Tensor) -> torch.Tensor:
        hidden_states = self.backbone.embeddings(x)
        position_embeddings = self.backbone.rope_embeddings(x)

        patch_count = self.height * self.width
        num_embeds = hidden_states.shape[1] - patch_count
        for i, layer in enumerate(self._backbone_layers()):
            apply_adapter = i < len(self.adapters)

            if apply_adapter:
                adapter = hidden_states[:, num_embeds:, :]
                batch_size, _, hidden_size = adapter.shape
                adapter = adapter.transpose(1, 2).reshape(batch_size, hidden_size, self.height, self.width)
                adapter = self.adapters[i](adapter)
                adapter = adapter.reshape(batch_size, hidden_size, patch_count).transpose(1, 2)
                adapter = adapter * self.adapter_scales[i]

            if apply_adapter and self.adapter_placement == "pre_block":
                hidden_states = torch.cat((
                    hidden_states[:, :num_embeds, :],
                    hidden_states[:, num_embeds:, :] + adapter,
                ), dim=1)

            hidden_states = layer(hidden_states, position_embeddings=position_embeddings)

            if apply_adapter and self.adapter_placement == "parallel":
                extra_tokens = hidden_states[:, :num_embeds, :]
                patch_tokens = hidden_states[:, num_embeds:, :] + adapter
                hidden_states = torch.cat((extra_tokens, patch_tokens), dim=1)

        sequence_output = self.backbone.norm(hidden_states)
        pooler_output = sequence_output[:, 0, :]
        return self.head(pooler_output)  # (B, num_classes)

    def get_optimizer_scheduler(self):
        params = [
            {"params": [p for p in self.backbone.parameters() if p.requires_grad], "lr": 2e-5},
            {"params": self.head.parameters(), "lr": 1e-4},
        ]
        if self.use_dw:
            params.extend([
                {"params": self.adapters.parameters(), "lr": 1e-2},
                {"params": self.adapter_scales, "lr": 1e-4},
            ])
        optimizer = torch.optim.AdamW(params=params, weight_decay=1e-5)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=30, T_mult=2, eta_min=1e-6
        )
        return optimizer, lr_scheduler
