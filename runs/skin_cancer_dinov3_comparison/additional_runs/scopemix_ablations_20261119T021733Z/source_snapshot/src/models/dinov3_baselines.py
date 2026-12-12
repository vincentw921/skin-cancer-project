"""DINOv3 ports of comparison methods; see docs/baselines.md for deviations."""
import torch
from torch import nn

from models.baseline_config import resolve_baseline_config
from models.baselines import AdaptFormer, Convpass, Mona, ConvAdapter, Telescopic, FreqFit, LKA
from models.dinov3 import DinoV3ViTB16Classifier


class DinoV3BaselineClassifier(DinoV3ViTB16Classifier):
    def __init__(self, num_classes, method="linear_probe", baseline_config=None, **kwargs):
        if kwargs.pop("use_dw", False) or kwargs.pop("lora_rank", 0):
            raise ValueError("Baselines cannot be combined with DW adapters or LoRA")
        kwargs.pop("dw_config", None)
        super().__init__(num_classes=num_classes, use_dw=False, lora_rank=0, **kwargs)
        self.method = method
        self.baseline_config = resolve_baseline_config(method, baseline_config)
        self.backbone.requires_grad_(method == "full_finetune")
        dim = self.backbone.config.hidden_size
        depth = len(self._backbone_layers())
        self.baseline_adapters = nn.ModuleList()
        # Keep head initialization and subsequent augmentation RNG identical.
        with torch.random.fork_rng(devices=[]):
            for index in range(depth):
                config = self.baseline_config
                if method in ("linear_probe", "full_finetune"):
                    break
                if method == "telescopic":
                    requested = max(8, int(config["base_dim"] * (index + 1) / depth * .5))
                    factory = lambda: Telescopic(dim, requested, dropout=config["dropout"], scale=config["scale"])
                elif method == "freqfit":
                    factory = lambda: FreqFit(dim, self.height * self.width)
                else:
                    cls = {"adaptformer": AdaptFormer, "convpass": Convpass, "mona": Mona,
                           "conv_adapter": ConvAdapter, "lka": LKA}[method]
                    factory = lambda: cls(dim, **config)
                count = 2 if method in ("convpass", "mona", "telescopic") else 1
                self.baseline_adapters.append(nn.ModuleList([factory() for _ in range(count)]))
        if method == "linear_probe":
            self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.method == "linear_probe":
            self.backbone.eval()
        return self

    def forward(self, x):
        if self.method == "linear_probe":
            with torch.no_grad():
                features = self.backbone(pixel_values=x).pooler_output
            return self.head(features)
        if self.method == "full_finetune":
            return super().forward(x)
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError("Input resolution must match image_size")
        hidden = self.backbone.embeddings(x)
        positions = self.backbone.rope_embeddings(x)
        for layer, adapters in zip(self._backbone_layers(), self.baseline_adapters):
            hidden = self._forward_layer(layer, adapters, hidden, positions)
        return self.head(self.backbone.norm(hidden)[:, 0])

    def _forward_layer(self, layer, adapters, x, positions):
        def correction(index, tokens):
            return adapters[index](tokens, self.height, self.width)

        if self.method == "freqfit":
            x = x + correction(0, x)
            return layer(x, position_embeddings=positions)

        normed = layer.norm1(x)
        attention, _ = layer.attention(normed, position_embeddings=positions)
        attention = layer.layer_scale1(attention)
        if self.method == "telescopic":
            attention = attention + correction(0, attention)
        x = x + layer.drop_path(attention)
        if self.method == "convpass":
            x = x + layer.drop_path(correction(0, normed))
        elif self.method in ("mona", "lka"):
            x = x + correction(0, x)

        normed = layer.norm2(x)
        mlp = layer.layer_scale2(layer.mlp(normed))
        if self.method == "telescopic":
            mlp = mlp + correction(1, mlp)
        output = x + layer.drop_path(mlp)
        if self.method == "adaptformer":
            output = output + correction(0, x)
        elif self.method == "conv_adapter":
            output = output + correction(0, normed)
        elif self.method == "convpass":
            output = output + layer.drop_path(correction(1, normed))
        elif self.method == "mona":
            output = output + correction(1, output)
        elif self.method == "lka":
            output = output + correction(0, output)
        return output

    def get_optimizer_scheduler(self):
        groups = [
            {"params": [p for p in self.backbone.parameters() if p.requires_grad], "lr": 2e-5},
            {"params": self.head.parameters(), "lr": 1e-4},
            {"params": self.baseline_adapters.parameters(), "lr": 1e-3},
        ]
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2, eta_min=1e-6)
        return optimizer, scheduler
