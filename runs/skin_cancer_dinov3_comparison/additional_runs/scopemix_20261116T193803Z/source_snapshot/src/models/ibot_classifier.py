# models/ibot_classifier.py
import sys

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download

from models.adapters import DEFAULT_DW_CONFIG, build_adapters, resolve_dw_config
from models.lora import apply_lora_to_fused_qv


def _load_ibot_backbone(model_ckpt: str):
    """
    Loads the ViTv2 backbone from an `OK-AI/ibot-*-pretrain-in1k` checkpoint.

    These are custom-code HF repos (`auto_map` -> `configuration_vitv2.py` /
    `modelling_vitv2.py`, plus a `hf_src/` package of custom layers) --
    `AutoModel.from_pretrained(model_ckpt, trust_remote_code=True)` fails
    here: transformers' dynamic-module loader statically scans
    `modelling_vitv2.py`'s imports and treats the repo's own sibling files
    (`hf_src`, `configuration_vitv2`) as missing *pip* packages rather than
    local modules to download alongside it, and errors out before ever
    fetching them. Worked around by downloading the full repo snapshot
    ourselves and importing directly off disk, which sidesteps that import
    check entirely.

    SECURITY NOTE: this executes arbitrary Python code shipped in the
    `OK-AI/ibot-*` HF repos (`modelling_vitv2.py`, everything under
    `hf_src/`) on import, same as `trust_remote_code=True` would -- there is
    no sandboxing. Only call this for checkpoints you trust.

    Not safe to load two different `OK-AI/ibot-*` checkpoints in the same
    process: both repos define top-level modules with the same names
    (`configuration_vitv2`, `modelling_vitv2`, `hf_src`), so the second
    `import` would hit Python's `sys.modules` cache and silently reuse the
    first repo's code instead of the second's. Fine in practice here since
    each `main_skin_cancer_ibot_*.py` run is its own process.
    """
    snapshot_path = snapshot_download(model_ckpt)
    if snapshot_path not in sys.path:
        sys.path.insert(0, snapshot_path)

    from configuration_vitv2 import ViTv2Config
    from modelling_vitv2 import ViTv2PretrainedModel

    config = ViTv2Config.from_pretrained(model_ckpt)
    wrapper = ViTv2PretrainedModel.from_pretrained(model_ckpt, config=config)
    return wrapper.backbone


class IBOTClassifier(nn.Module):
    """
    Plug-and-play classifier around `OK-AI/ibot-*-pretrain-in1k` checkpoints
    (`ibot-vits16-pretrain-in1k`, `ibot-vitb16-pretrain-in1k`) -- iBOT
    (Image BERT pretraining with Online Tokenizer), a DINO/DINOv2-style ViT.

    Loaded via `_load_ibot_backbone` (see its docstring) rather than
    `transformers.AutoModel`, since the standard `trust_remote_code=True`
    path fails on this repo's nested `hf_src/` package. Architecturally a
    plain CLS-token ViT for these particular configs (`num_register_tokens=0`,
    no RoPE, standard learned position embeddings interpolated via
    `backbone.prepare_tokens_with_masks`), so the same "drop the last
    layer's adapter" reasoning applies as the other CLS-token classifiers
    (see `google_vit_classifier.GoogleViTClassifier`'s docstring).

    - Expects input: float tensor of shape (B, 3, H, W), range either [0,1] or [0,255].
    - Returns raw logits of shape (B, num_classes).

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    image_size : int
        Input resolution. Defaults to 224 (these checkpoints' native
        resolution). Position embeddings are interpolated via the
        backbone's own `interpolate_pos_encoding`, so other resolutions
        should work but haven't been exercised here.
    model_ckpt : str
        HF Hub repo id, e.g. 'OK-AI/ibot-vits16-pretrain-in1k' or
        'OK-AI/ibot-vitb16-pretrain-in1k'.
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
        model_ckpt: str = "OK-AI/ibot-vits16-pretrain-in1k",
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

        backbone = _load_ibot_backbone(model_ckpt)
        self.backbone = backbone

        patch_size = backbone.patch_size
        assert image_size % patch_size == 0
        self.height = image_size // patch_size
        self.width = image_size // patch_size

        if use_dw or lora_rank > 0:
            for param in self.backbone.parameters():
                param.requires_grad = False

        if lora_rank > 0:
            apply_lora_to_fused_qv(self._backbone_layers(), lora_rank)

        if use_dw:
            dim = backbone.embed_dim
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

        hidden = backbone.embed_dim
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

        out = self.backbone(x)  # dict with "latent" = normed CLS token, see ViTv2.forward_features
        feats = out["latent"]
        return self.head(feats)

    def _forward_adapted(self, x: torch.Tensor) -> torch.Tensor:
        # Bundles patch_embed + cls_token concat + interpolated pos_embed
        # (and register-token insertion, N/A here since num_register_tokens=0).
        x = self.backbone.prepare_tokens_with_masks(x)

        patch_count = self.height * self.width
        num_prefix = x.shape[1] - patch_count  # 1 (CLS) for these checkpoints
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
