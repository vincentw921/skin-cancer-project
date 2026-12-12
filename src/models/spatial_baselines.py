"""ConvPass and Conv-Adapter ports for the existing DeiT, iBOT and SwinV2 loaders.

ViTs use normalized sublayer inputs. SwinV2 is post-normalized: its parallel
branches consume the raw sublayer input and are added after the native norm.
Swin convolutions cover the full stage grid, not isolated attention windows.
"""
import torch
from torch import nn

from models.baseline_config import resolve_baseline_config
from models.baselines import Convpass, ConvAdapter


class SpatialBaselineClassifier(nn.Module):
    def __init__(self, num_classes, backbone_family, method, baseline_config=None, **kwargs):
        super().__init__()
        if method not in ("convpass", "conv_adapter"):
            raise ValueError("Only ConvPass and Conv-Adapter are supported")
        if kwargs.pop("use_dw", False) or kwargs.pop("lora_rank", 0):
            raise ValueError("Spatial baselines cannot be combined with DW adapters or LoRA")
        kwargs.pop("dw_config", None)
        if backbone_family == "deit":
            from models.deit_classifier import DeiTClassifier as Classifier
        elif backbone_family == "ibot":
            from models.ibot_classifier import IBOTClassifier as Classifier
        elif backbone_family == "swinv2":
            from models.swinv2_classifier import SwinV2Classifier as Classifier
        else:
            raise ValueError(f"Unsupported backbone: {backbone_family}")
        base = Classifier(num_classes=num_classes, use_dw=False, lora_rank=0, **kwargs)
        self.backbone, self.head = base.backbone, base.head
        self.backbone.requires_grad_(False)
        self.use_dw = False
        self.method, self.backbone_family = method, backbone_family
        self.image_size = base.image_size
        self.baseline_config = resolve_baseline_config(method, baseline_config)
        if backbone_family == "swinv2":
            dimensions = [dim for dim, depth in zip(base.stage_dims, base.depths) for _ in range(depth)]
        else:
            self.height, self.width = base.height, base.width
            dimensions = [self.backbone.config.hidden_size] * len(base._backbone_layers()) if backbone_family == "deit" else [self.backbone.embed_dim] * len(base._backbone_layers())
            if backbone_family == "ibot" and any(getattr(block, "sample_drop_ratio", 0) for block in base._backbone_layers()):
                raise ValueError("iBOT port requires the cached checkpoints' zero stochastic-depth setting")
        factory = Convpass if method == "convpass" else ConvAdapter
        with torch.random.fork_rng(devices=[]):
            self.baseline_adapters = nn.ModuleList([
                nn.ModuleList([factory(dim, **self.baseline_config)
                               for _ in range(2 if method == "convpass" else 1)])
                for dim in dimensions
            ])

    def forward(self, images):
        if images.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError("Input resolution must match image_size")
        if self.backbone_family == "swinv2":
            return self._forward_swin(images)
        if self.backbone_family == "deit":
            x = self.backbone.embeddings(images, interpolate_pos_encoding=True)
            for block, adapters in zip(self.backbone.layers, self.baseline_adapters):
                normed = block.layernorm_before(x)
                attention, _ = block.attention(normed)
                x = x + block.dropout(attention)
                if self.method == "convpass":
                    x = x + adapters[0](normed, self.height, self.width)
                normed = block.layernorm_after(x)
                x = x + block.dropout(block.mlp(normed))
                x = x + adapters[-1](normed, self.height, self.width)
            x = self.backbone.layernorm(x)
        else:
            x = self.backbone.prepare_tokens_with_masks(images)
            for block, adapters in zip(self.backbone.blocks, self.baseline_adapters):
                normed = block.norm1(x)
                x = x + block.drop_path1(block.ls1(block.attn(normed)))
                if self.method == "convpass":
                    x = x + block.drop_path1(adapters[0](normed, self.height, self.width))
                normed = block.norm2(x)
                x = x + block.drop_path2(block.ls2(block.mlp(normed)))
                correction = adapters[-1](normed, self.height, self.width)
                x = x + (block.drop_path2(correction) if self.method == "convpass" else correction)
            x = self.backbone.norm(x)
        return self.head(x[:, 0])

    def _forward_swin(self, images):
        x, dimensions = self.backbone.embeddings(images, interpolate_pos_encoding=True)
        index = 0
        for stage in self.backbone.encoder.layers:
            for block in stage.blocks:
                x = self._swin_block(block, self.baseline_adapters[index], x, dimensions)
                index += 1
            if stage.downsample is not None:
                x = stage.downsample(x, dimensions)
                dimensions = tuple((size + 1) // 2 for size in dimensions)
        return self.head(self.backbone.layernorm(x).mean(dim=1))

    def _swin_block(self, block, adapters, x, dimensions):
        # Preserve HF's native window attention, shift, padding and post-norm
        # ordering; insert full-grid adapter branches at the two residual sites.
        from transformers.models.swinv2.modeling_swinv2 import window_partition, window_reverse
        height, width = dimensions
        batch, _, channels = x.shape
        windows, padding = block.maybe_pad(x.view(batch, height, width, channels), height, width)
        padded_height, padded_width = windows.shape[1:3]
        if block.shift_size > 0:
            windows = torch.roll(windows, (-block.shift_size, -block.shift_size), (1, 2))
        windows = window_partition(windows, block.window_size).view(-1, block.window_size ** 2, channels)
        mask = block.get_attn_mask(padded_height, padded_width, dtype=windows.dtype)
        if mask is not None:
            mask = mask.to(windows.device)
        attention = block.attention(windows, mask, output_attentions=False)[0]
        attention = window_reverse(attention.view(-1, block.window_size, block.window_size, channels),
                                   block.window_size, padded_height, padded_width)
        if block.shift_size > 0:
            attention = torch.roll(attention, (block.shift_size, block.shift_size), (1, 2))
        if padding[3] > 0 or padding[5] > 0:
            attention = attention[:, :height, :width].contiguous()
        attention = block.layernorm_before(attention.view(batch, height * width, channels))
        output = x + block.drop_path(attention)
        if self.method == "convpass":
            output = output + block.drop_path(adapters[0](x, height, width))
        mlp = block.layernorm_after(block.output(block.intermediate(output)))
        correction = adapters[-1](output, height, width)
        return output + block.drop_path(mlp) + (block.drop_path(correction) if self.method == "convpass" else correction)
