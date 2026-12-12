"""Spatial/token building blocks for DINOv3 ports. Provenance: docs/baselines.md.

These implement the published operations, not the original training protocols.
All forwards return a correction; residual placement belongs to the classifier.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def spatial_tokens(x, height, width, operation, *, filter_prefix=True):
    """Filter patches on their grid; each prefix token is an isolated 1x1 grid."""
    batch, tokens, channels = x.shape
    prefix = tokens - height * width
    if prefix < 0:
        raise ValueError("Token count is smaller than the patch grid")
    patches = x[:, prefix:].transpose(1, 2).reshape(batch, channels, height, width)
    patches = operation(patches).flatten(2).transpose(1, 2)
    extra = x[:, :prefix]
    if prefix and filter_prefix:
        extra = operation(extra.reshape(batch * prefix, channels, 1, 1))
        extra = extra.reshape(batch, prefix, -1)
    return torch.cat((extra, patches), dim=1)


class AdaptFormer(nn.Module):
    def __init__(self, dim, bottleneck=64, dropout=.1, scale=.1):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = scale
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x, height, width):
        return self.scale * self.up(self.dropout(F.relu(self.down(x))))


class Convpass(nn.Module):
    def __init__(self, dim, bottleneck=8, dropout=.1, scale=1.):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.conv = nn.Conv2d(bottleneck, bottleneck, 3, padding=1)
        self.up = nn.Linear(bottleneck, dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = scale
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.weight[:, :, 1, 1].copy_(torch.eye(bottleneck))
        nn.init.zeros_(self.conv.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x, height, width):
        x = self.down(x)
        x = x * torch.sigmoid(1.702 * x)
        x = spatial_tokens(x, height, width, self.conv)
        x = x * torch.sigmoid(1.702 * x)
        return self.scale * self.up(self.dropout(x))


class Mona(nn.Module):
    def __init__(self, dim, bottleneck=64, dropout=.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.norm_scale = nn.Parameter(torch.full((dim,), 1e-6))
        self.input_scale = nn.Parameter(torch.ones(dim))
        self.down = nn.Linear(dim, bottleneck)
        self.filters = nn.ModuleList([
            nn.Conv2d(bottleneck, bottleneck, k, padding=k // 2, groups=bottleneck)
            for k in (3, 5, 7)
        ])
        self.pointwise = nn.Conv2d(bottleneck, bottleneck, 1)
        self.up = nn.Linear(bottleneck, dim)
        self.dropout = nn.Dropout(dropout)
        for projection in (self.down, self.up):
            nn.init.trunc_normal_(projection.weight, std=.02)
            nn.init.zeros_(projection.bias)

    def spatial(self, x):
        x = x + sum(conv(x) for conv in self.filters) / 3
        return x + self.pointwise(x)

    def forward(self, x, height, width):
        x = self.down(self.norm(x) * self.norm_scale + x * self.input_scale)
        x = spatial_tokens(x, height, width, self.spatial)
        return self.up(self.dropout(F.gelu(x)))


class ConvAdapter(nn.Module):
    """Grouped spatial down-projection -> ReLU -> pointwise up-projection."""
    def __init__(self, dim, reduction=16, kernel_size=3):
        super().__init__()
        width = dim // reduction
        if width < 1 or dim % width:
            raise ValueError("Conv-Adapter width (hidden_size // reduction) must divide hidden_size")
        self.down = nn.Conv2d(dim, width, kernel_size, padding=kernel_size // 2, groups=width)
        self.up = nn.Conv2d(width, dim, 1)
        self.scale = nn.Parameter(torch.ones(1, dim, 1, 1))

    def spatial(self, x):
        return self.up(F.relu(self.down(x))) * self.scale

    def forward(self, x, height, width):
        return spatial_tokens(x, height, width, self.spatial)


class Telescopic(nn.Module):
    def __init__(self, dim, bottleneck, dropout=.1, scale=.1):
        super().__init__()
        bottleneck = max(8, min(bottleneck, dim // 4))
        self.down = nn.Linear(dim, bottleneck, bias=False)
        self.norm = nn.LayerNorm(bottleneck)
        self.up = nn.Linear(bottleneck, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, x, height, width):
        return self.scale * self.up(self.dropout(F.silu(self.norm(self.down(x)))))


class FreqFit(nn.Module):
    """One-dimensional FFT along the flattened patch sequence (reference default)."""
    def __init__(self, dim, patch_count):
        super().__init__()
        self.patch_count = patch_count
        self.weight = nn.Parameter(torch.randn(patch_count // 2 + 1, dim, 2) * .02)
        self.scale = nn.Parameter(torch.empty(dim).normal_(1, .02))
        self.shift = nn.Parameter(torch.empty(dim).normal_(0, .02))

    def forward(self, x, height, width):
        if height * width != self.patch_count:
            raise ValueError("FreqFit resolution must match its configured frequency weights")
        prefix = x.shape[1] - self.patch_count
        patches = x[:, prefix:].float()
        # CUDA FFT does not support arbitrary sequence lengths in float16.
        with torch.autocast(device_type=x.device.type, enabled=False):
            spectrum = torch.fft.rfft(patches, dim=1, norm="ortho")
            spectrum = spectrum * torch.view_as_complex(self.weight.float().contiguous())
            filtered = torch.fft.irfft(spectrum, n=self.patch_count, dim=1, norm="ortho")
            correction = filtered * self.scale.float() + self.shift.float()
        return torch.cat((torch.zeros_like(x[:, :prefix]), correction.to(x.dtype)), dim=1)


class LKA(nn.Module):
    def __init__(self, dim, bottleneck=16, kernel_size=51, small_kernel=5, dropout=.1):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck, bias=False)
        self.large = nn.Conv2d(bottleneck, bottleneck, kernel_size, padding=kernel_size // 2,
                               groups=bottleneck, bias=False)
        self.small = nn.Conv2d(bottleneck, bottleneck, small_kernel, padding=small_kernel // 2,
                               groups=bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        for projection in (self.down, self.up):
            nn.init.trunc_normal_(projection.weight, std=.01)
        for conv in (self.large, self.small):
            nn.init.kaiming_normal_(conv.weight, mode="fan_out")

    def forward(self, x, height, width):
        x = F.gelu(self.down(x))
        x = spatial_tokens(x, height, width, lambda y: self.large(y) + self.small(y), filter_prefix=False)
        return self.up(self.dropout(F.gelu(x)))
