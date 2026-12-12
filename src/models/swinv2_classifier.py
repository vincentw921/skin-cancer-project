# models/swinv2_classifier.py
import os

import torch
import torch.nn as nn

from transformers import Swinv2Config, Swinv2Model

from models.lora import apply_lora_to_qv_swin, lora_state_dict, load_lora_state_dict
from models.adapters import DEFAULT_DW_CONFIG, build_adapters, resolve_dw_config


class SwinV2Classifier(nn.Module):
    """
    Plug-and-play classifier around Hugging Face's Swin Transformer V2
    (`microsoft/swinv2-*` checkpoints, e.g. `microsoft/swinv2-small-patch4-window8-256`,
    `microsoft/swinv2-base-patch4-window8-256`,
    `microsoft/swinv2-large-patch4-window12to24-192to384-22kto1k-ft`).

    Structurally different from `dinov3.DinoV3ViTB16Classifier` /
    `google_vit_classifier.GoogleViTClassifier` / `deit_classifier.DeiTClassifier`
    in two ways that change how the DW-conv adapter is wired in:

      1. Swin has no CLS/prefix token -- every token is a patch token, and
         classification pools by averaging the final sequence (matching HF's
         own `Swinv2Model` pooler), not by reading a single position. Since
         every position contributes to the pooled output, there's no "dead"
         final layer the way there is for CLS-token architectures (see
         `use_dw` below) -- an adapter is built and applied for *every*
         block, including the last.
      2. Swin is hierarchical: it has `len(config.depths)` stages (4 for the
         standard configs), and each stage's blocks share one (channel dim,
         height, width) triple that's fixed within the stage but different
         between stages -- channels double and height/width roughly halve
         (via `Swinv2PatchMerging`) between consecutive stages. So instead
         of one `DWConvAdapter` config shared by every layer (as in the
         other three classifiers), `self.adapters` holds one adapter per
         block with that block's *stage's* dim/height/width, flattened into
         a single list in block order. Shared modes tie filters within
         a stage, while stages with different widths use separate banks.

    - Expects input: float tensor of shape (B, 3, H, W), range either [0,1] or [0,255].
    - Returns raw logits of shape (B, num_classes).

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    image_size : int
        Input resolution. Swinv2's relative position bias is computed by a small
        MLP over log-spaced coordinates (continuous position bias), which is
        resolution-adaptive by design, so `image_size` need not match the
        checkpoint's native resolution; embeddings are computed with
        `interpolate_pos_encoding=True` for the (rare, absolute) case where the
        config also has learned absolute position embeddings.
    model_ckpt : str
        HF model id, e.g. 'microsoft/swinv2-base-patch4-window8-256'.
    dropout : float
        Extra dropout before the final classifier head.
    use_dw : bool
        If True, adds a `DWConvAdapter` injected into the patch tokens after every
        backbone block (including the last -- see class docstring), scaled by a
        learned per-block coefficient. If False, no DW-conv adapter parameters are
        created.
    dw_config : dict, optional
        Bundles every DW-conv-adapter knob; only used when `use_dw` is True. Any key
        left out of the dict falls back to `DEFAULT_DW_CONFIG`'s value. See
        `models.dinov3.DinoV3ViTB16Classifier`'s docstring for the meaning of each key.
    lora_rank : int
        Rank of a LoRA adapter applied to the Q and V projections of every backbone
        attention block. If 0, LoRA is skipped. If > 0, the backbone is frozen before
        the LoRA adapters are attached.
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 256,
        model_ckpt: str = "microsoft/swinv2-base-patch4-window8-256",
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

        config = Swinv2Config.from_pretrained(
            model_ckpt,
            num_labels=num_classes,
            id2label={i: f"class_{i}" for i in range(num_classes)},
            label2id={f"class_{i}": i for i in range(num_classes)},
        )

        backbone = Swinv2Model.from_pretrained(model_ckpt, config=config, add_pooling_layer=False)
        backbone.config.image_size = image_size
        self.backbone = backbone

        assert image_size % backbone.config.patch_size == 0
        self.depths = list(backbone.config.depths)
        self.num_stages = len(self.depths)

        # dim/height/width at the *input* of each stage (before that stage's
        # blocks run); doubles/halves respectively after each stage except
        # the last, mirroring Swinv2PatchMerging's own (h+1)//2 rounding.
        self.stage_dims = []
        self.stage_heights = []
        self.stage_widths = []
        dim = backbone.config.embed_dim
        height = width = image_size // backbone.config.patch_size
        for stage_idx in range(self.num_stages):
            self.stage_dims.append(dim)
            self.stage_heights.append(height)
            self.stage_widths.append(width)
            if stage_idx < self.num_stages - 1:
                dim *= 2
                height = (height + 1) // 2
                width = (width + 1) // 2

        if use_dw or lora_rank > 0:
            for param in self.backbone.parameters():
                param.requires_grad = False

        if lora_rank > 0:
            apply_lora_to_qv_swin(self._backbone_stages(), lora_rank)

        # Every Swin block contributes to mean pooling, including the last.
        # Equal-width blocks share a bank; stage transitions use a new bank.
        if use_dw:
            layer_shapes = [
                (self.stage_dims[i], self.stage_heights[i], self.stage_widths[i])
                for i, depth in enumerate(self.depths) for _ in range(depth)
            ]
            # Isolate adapter initialization so changing the number of
            # filters does not change head initialization or the data RNG.
            with torch.random.fork_rng(devices=[]):
                self.adapters = build_adapters(layer_shapes, self.dw_config)
            self.adapter_scales = nn.Parameter(torch.full((len(self.adapters),), 1e-4))

        # NOTE: deliberately not `backbone.config.hidden_size` -- confirmed by
        # direct inspection that it's wrong (768) for at least the
        # `swinv2-base-patch4-window8-256` checkpoint, whose actual final
        # hidden state has `embed_dim * 2**(num_stages-1)` = 128*8 = 1024
        # channels (verified against the model's own layernorm shape and a
        # real forward pass). `stage_dims[-1]` is computed from `embed_dim`
        # directly and matches reality.
        hidden = self.stage_dims[-1]
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )

    @property
    def device(self):
        return next(self.backbone.parameters()).device

    def _backbone_stages(self):
        return self.backbone.encoder.layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns raw logits (B, num_classes)
        """
        if self.use_dw:
            return self._forward_adapted(x)

        out = self.backbone(pixel_values=x, interpolate_pos_encoding=True)
        feats = out.last_hidden_state.mean(dim=1)  # matches Swinv2Model's own AdaptiveAvgPool1d(1) pooler
        return self.head(feats)  # (B, num_classes)

    def _forward_adapted(self, x: torch.Tensor) -> torch.Tensor:
        hidden_states, input_dimensions = self.backbone.embeddings(x, interpolate_pos_encoding=True)

        flat_idx = 0
        for stage in self._backbone_stages():
            height, width = input_dimensions
            for block in stage.blocks:
                batch_size, _, hidden_size = hidden_states.shape
                adapter = hidden_states.transpose(1, 2).reshape(batch_size, hidden_size, height, width)
                adapter = self.adapters[flat_idx](adapter)
                adapter = adapter.reshape(batch_size, hidden_size, height * width).transpose(1, 2)
                adapter = adapter * self.adapter_scales[flat_idx]

                hidden_states = block(hidden_states, input_dimensions, False)[0]
                hidden_states = hidden_states + adapter

                flat_idx += 1

            if stage.downsample is not None:
                hidden_states = stage.downsample(hidden_states, input_dimensions)
                input_dimensions = ((height + 1) // 2, (width + 1) // 2)

        sequence_output = self.backbone.layernorm(hidden_states)
        pooled_output = sequence_output.mean(dim=1)
        return self.head(pooled_output)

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
    def load_model(cls, path: str) -> "SwinV2Classifier":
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
            model.backbone = Swinv2Model.from_pretrained(path, add_pooling_layer=False)

        if model.use_dw:
            dwconv_sd = torch.load(os.path.join(path, "DWConv.pt"), map_location="cpu")
            model.adapters.load_state_dict(dwconv_sd["adapters"])
            model.adapter_scales.data.copy_(dwconv_sd["adapter_scales"])

        head_sd = torch.load(os.path.join(path, "head.pt"), map_location="cpu")
        model.head.load_state_dict(head_sd)

        return model
