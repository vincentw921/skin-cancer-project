# models/adapters.py
"""
Configurable adapter blocks applied to patch grids at classifier-defined
insertion points. Each `DWConvAdapter` composes a depthwise-conv
adapter with a couple of optional extensions:

  - pointwise mix: a learned 1x1 conv applied after the depthwise conv, in
    one of two parameterizations: a grouped conv, or a LoRA-style low-rank
    factorization (D -> r -> D).
  - spatial gate: a 1x1 conv producing a single-channel sigmoid attention map
    that reweights the adapter output before it's returned to the caller.
  - norm_type: swappable BatchNorm / InstanceNorm / GroupNorm (affine, i.e.
    a learned per-channel scale+shift on top of group statistics) / LayerNorm
    / none.

`build_adapters` supports independent filters, filters shared across equal-width
layers, and shared filters with per-layer input scale/shift. Normalization stays
local to each layer; residual coefficients are owned by the classifier.
"""
import torch
import torch.nn as nn


ADAPTER_MODES = ("independent", "shared", "shared_modulated")
DEFAULT_DW_CONFIG = {
    "norm_type": "batch",
    "pointwise_mix": True,
    "pointwise_mix_mode": "grouped",
    "pointwise_mix_groups": 8,
    "pointwise_mix_rank": 8,
    "channel_shuffle": False,
    "kernel_size": 3,
    "kernel_sizes": None,
    "spatial_gating": False,
    "adapter_mode": "independent",
    "groupnorm_groups": 8,
    "norm_position": "pre",
    "layer_overrides": {},
    "dropout": 0.0,
}


def resolve_dw_config(config=None):
    """Reject unsupported keys rather than silently changing an experiment."""
    config = config or {}
    unknown = set(config) - DEFAULT_DW_CONFIG.keys()
    if unknown:
        raise ValueError(f"Unknown adapter configuration keys: {sorted(unknown)}")
    resolved = {**DEFAULT_DW_CONFIG, **config}
    if resolved["adapter_mode"] not in ADAPTER_MODES:
        raise ValueError(f"Unknown adapter_mode: {resolved['adapter_mode']!r}")
    _kernel_sizes(resolved["kernel_size"], resolved["kernel_sizes"])
    if not isinstance(resolved["dropout"], (int, float)) or not 0 <= resolved["dropout"] < 1:
        raise ValueError("Adapter dropout must be in [0, 1)")
    overrides = resolved["layer_overrides"]
    if not isinstance(overrides, dict):
        raise ValueError("layer_overrides must map adapter indices to settings")
    if overrides and resolved["adapter_mode"] != "independent":
        raise ValueError("layer_overrides requires independent adapters")
    normalized = {}
    for index, values in overrides.items():
        if isinstance(index, bool) or str(index) != str(int(index)):
            raise ValueError("layer_overrides indices must be integers")
        if not isinstance(values, dict) or set(values) - {"kernel_size", "pointwise_mix_groups"}:
            raise ValueError("Layer overrides support kernel_size and pointwise_mix_groups only")
        if "kernel_size" in values:
            _kernel_sizes(values["kernel_size"], None)
            if resolved["kernel_sizes"] is not None:
                raise ValueError("Layer kernel overrides cannot be combined with kernel_sizes")
        groups = values.get("pointwise_mix_groups", 1)
        if isinstance(groups, bool) or not isinstance(groups, int) or groups <= 0:
            raise ValueError("Layer pointwise groups must be positive integers")
        normalized[str(int(index))] = dict(values)
    resolved["layer_overrides"] = normalized
    return resolved


def _kernel_sizes(kernel_size, kernel_sizes):
    """Explicit kernel_sizes overrides the legacy single kernel_size setting."""
    sizes = [kernel_size] if kernel_sizes is None else kernel_sizes
    if not isinstance(sizes, (tuple, list)) or not sizes:
        raise ValueError("kernel_sizes must be a nonempty list of positive odd integers")
    if any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 or k % 2 == 0 for k in sizes):
        raise ValueError("Kernel sizes must be positive odd integers")
    if len(set(sizes)) != len(sizes):
        raise ValueError("kernel_sizes must be unique")
    return tuple(sizes)


class MultiScaleDepthwiseConv(nn.Module):
    """Average parallel, full-width depthwise filters on the same patch grid."""

    def __init__(self, dim, kernel_sizes):
        super().__init__()
        self.in_channels = dim
        self.convs = nn.ModuleList([
            nn.Conv2d(dim, dim, kernel_size=k, padding=k // 2, groups=dim)
            for k in kernel_sizes
        ])

    def forward(self, x):
        return sum(conv(x) for conv in self.convs) / len(self.convs)


class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dim of a (B, C, H, W) tensor."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


def _channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    """
    ShuffleNet-style channel shuffle: splits C channels into `groups`,
    transposes group and within-group axes, then flattens back to C. Zero
    learned parameters; lets a later grouped conv mix channels that were
    isolated in an earlier grouped conv.
    """
    b, c, h, w = x.shape
    channels_per_group = c // groups
    x = x.view(b, groups, channels_per_group, h, w)
    x = x.transpose(1, 2).contiguous()
    return x.view(b, c, h, w)


def make_norm2d(norm_type: str, dim: int, num_groups: int = 8) -> nn.Module:
    """
    Builds a normalization layer for a (B, C, H, W) tensor.

    norm_type: one of "batch", "instance", "group", "layer", "none". "group"
    uses affine=True, giving it a learned per-channel scale/shift on top of
    the group statistics.
    """
    if norm_type == "batch":
        return nn.BatchNorm2d(dim)
    if norm_type == "instance":
        return nn.InstanceNorm2d(dim, affine=True)
    if norm_type == "group":
        groups = min(num_groups, dim)
        while dim % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, dim, affine=True)
    if norm_type == "layer":
        return LayerNorm2d(dim)
    if norm_type == "none":
        return nn.Identity()
    raise ValueError(f"Unknown norm_type: {norm_type!r}")


class DWConvAdapter(nn.Module):
    """
    One per-layer adapter block: GELU -> depthwise conv -> optional
    pointwise mix (1x1 conv) -> optional spatial gate. The caller scales the
    output and adds it to the residual stream. With `kernel_sizes=[3, 5, 7]`,
    depthwise convolution becomes the mean of three parallel full-width branches.
    The entire bank and pointwise mixer can share parameters across layers.

    `norm_position` controls where `norm` sits relative to the conv:
    "pre" (default) normalizes the GELU'd input before the conv, mirroring
    pre-activation ResNets / Pre-LN Transformers. "post" normalizes the conv
    (and pointwise-mix) output instead, right before the spatial gate is
    applied.

    `pointwise_mix`: if True (default), a learned 1x1 conv is applied after
    the depthwise conv; if False, the depthwise conv's output is used
    directly. `pointwise_mix_mode` picks how that 1x1 conv is parameterized:

      - "grouped" (default): a grouped conv with `pointwise_mix_groups`
        groups (fewer cross-channel parameters than a full 1x1 mix; groups
        stay mutually isolated unless `channel_shuffle` is also enabled).
      - "low_rank": a LoRA-style bottleneck, D -> r -> D, via two 1x1 convs
        (`pointwise_down`: D->r, no bias; `pointwise_up`: r->D), factoring
        the DxD mixing matrix as a rank-r product A@B instead of grouping
        it. r is `pointwise_mix_rank`. Unlike LoRA (which reparameterizes
        the backbone's existing, pretrained Q/V projections and so is
        zero-initialized to preserve their pretrained behavior exactly),
        this mixer has no pretrained function to preserve -- the whole
        DW-conv adapter branch is freshly initialized regardless of mode,
        with its scale already controlled by the caller's tiny-initialized
        `adapter_scales` -- so both `pointwise_down` and `pointwise_up`
        keep PyTorch's standard Conv2d init, same as the grouped mode's
        `pointwise_conv`.

    `channel_shuffle`: if True, shuffles channels across pointwise-mix
    groups right after the grouped 1x1 conv (DWConv -> grouped PWConv ->
    ChannelShuffle), so a later layer's grouped conv can mix channels that
    this layer's groups kept isolated. Zero added parameters. Requires
    `pointwise_mix=True` and `pointwise_mix_mode="grouped"`; a no-op when
    `pointwise_mix_groups` resolves to 1 (a full, ungrouped mix has nothing
    left to shuffle).
    """

    def __init__(
        self,
        dim: int,
        height: int,
        width: int,
        norm_type: str = "batch",
        kernel_size: int = 3,
        use_spatial_gate: bool = False,
        groupnorm_groups: int = 8,
        norm_position: str = "pre",
        pointwise_mix: bool = True,
        pointwise_mix_mode: str = "grouped",
        pointwise_mix_groups: int = 8,
        pointwise_mix_rank: int = 8,
        channel_shuffle: bool = False,
        modulation: bool = False,
        _shared_with=None,
        kernel_sizes=None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("Adapter dropout must be in [0, 1)")
        self.dropout = nn.Dropout(dropout)
        if norm_position not in ("pre", "post"):
            raise ValueError(f"Unknown norm_position: {norm_position!r}")
        self.norm_position = norm_position
        self.kernel_sizes = _kernel_sizes(kernel_size, kernel_sizes)
        if min(dim, groupnorm_groups, pointwise_mix_groups, pointwise_mix_rank) <= 0:
            raise ValueError("Channel dimensions, group counts, and ranks must be positive")
        if _shared_with is not None and _shared_with.conv.in_channels != dim:
            raise ValueError("Shared filters require matching channel widths")
        if _shared_with is not None and _shared_with.kernel_sizes != self.kernel_sizes:
            raise ValueError("Shared filters require matching kernel sizes")
        if modulation:
            self.input_scale = nn.Parameter(torch.ones(1, dim, 1, 1))
            self.input_shift = nn.Parameter(torch.zeros(1, dim, 1, 1))
        else:
            self.register_parameter("input_scale", None)
            self.register_parameter("input_shift", None)

        def conv(name, *args, **kwargs):
            # Reuse the actual module/Parameters, not copies of its weights.
            # Avoid initializing discarded filters (and consuming their RNG).
            if _shared_with is not None:
                return getattr(_shared_with, name)
            return nn.Conv2d(*args, **kwargs)

        self.gelu = nn.GELU()
        self.norm = make_norm2d(norm_type, dim, groupnorm_groups)

        if _shared_with is not None:
            self.conv = _shared_with.conv
        elif len(self.kernel_sizes) == 1:
            # Preserve legacy single-kernel state_dict names (conv.weight/bias).
            k = self.kernel_sizes[0]
            self.conv = nn.Conv2d(dim, dim, kernel_size=k, padding=k // 2, groups=dim)
        else:
            self.conv = MultiScaleDepthwiseConv(dim, self.kernel_sizes)

        self.pointwise_mix = pointwise_mix
        if self.pointwise_mix:
            if pointwise_mix_mode not in ("grouped", "low_rank"):
                raise ValueError(f"Unknown pointwise_mix_mode: {pointwise_mix_mode!r}")
            self.pointwise_mix_mode = pointwise_mix_mode

            if pointwise_mix_mode == "grouped":
                groups = min(pointwise_mix_groups, dim)
                while dim % groups != 0:
                    groups -= 1
                self.pointwise_conv = conv("pointwise_conv", dim, dim, kernel_size=1, groups=groups)
                self.shuffle_groups = groups
            else:
                rank = min(pointwise_mix_rank, dim)
                self.pointwise_down = conv("pointwise_down", dim, rank, kernel_size=1, bias=False)
                self.pointwise_up = conv("pointwise_up", rank, dim, kernel_size=1)

        if channel_shuffle and not (self.pointwise_mix and pointwise_mix_mode == "grouped"):
            raise ValueError("channel_shuffle=True requires pointwise_mix=True and pointwise_mix_mode='grouped'")
        self.channel_shuffle = channel_shuffle

        self.use_spatial_gate = use_spatial_gate
        if use_spatial_gate:
            self.gate_conv = conv("gate_conv", dim, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Depthwise convs run under fp16 autocast (unlike the norm layers,
        # which autocast auto-promotes to fp32) and can silently overflow
        # fp16's ~65504 range as the conv weights grow during training -
        # producing a fresh NaN with no warning. Force the whole branch to
        # fp32 to remove that failure mode; adapters are tiny relative to
        # the backbone so the extra cost is negligible.
        orig_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()

            # Modulate before GELU so scale/shift cannot be absorbed into
            # the affine normalization after the filter bank.
            if self.input_scale is not None:
                x = x * self.input_scale + self.input_shift
            x = self.gelu(x)

            if self.norm_position == "pre":
                x = self.norm(x)

            out = self.conv(x)
            if self.pointwise_mix:
                if self.pointwise_mix_mode == "grouped":
                    out = self.pointwise_conv(out)
                    if self.channel_shuffle:
                        out = _channel_shuffle(out, self.shuffle_groups)
                else:
                    out = self.pointwise_up(self.pointwise_down(out))

            if self.norm_position == "post":
                out = self.norm(out)

            out = self.dropout(out)

            if self.use_spatial_gate:
                gate = torch.sigmoid(self.gate_conv(out))
                out = out * gate

        return out.to(orig_dtype)


def build_adapters(layer_shapes, config=None):
    """Build one adapter per supplied (channels, height, width) insertion point.

    independent: each layer owns all filters and normalization parameters.
    shared: one trainable filter bank per channel width; per-layer norms remain.
    shared_modulated: shared plus identity-initialized input scale/shift per layer.

    The shared bank includes depthwise, pointwise, and optional gate convolutions.
    Swin stages have different widths and therefore require distinct banks.
    The classifier supplies insertion points and separate per-layer residual α.
    ModuleList.parameters() deduplicates tied Parameters for optimizers/counts.
    Rebuild with the same config before loading a state_dict to restore sharing.
    """
    cfg = resolve_dw_config(config)
    mode = cfg["adapter_mode"]
    layer_shapes = list(layer_shapes)
    overrides = {}
    for key, values in cfg["layer_overrides"].items():
        index = int(key)
        if index < 0:
            index += len(layer_shapes)
        if not 0 <= index < len(layer_shapes) or index in overrides:
            raise ValueError("Layer override index is out of range or duplicated")
        overrides[index] = values
    banks = {}
    adapters = nn.ModuleList()
    base_config = cfg
    for index, (dim, height, width) in enumerate(layer_shapes):
        cfg = {**base_config, **overrides.get(index, {})}
        if index in overrides and dim % cfg["pointwise_mix_groups"]:
            raise ValueError("Requested layer pointwise groups must divide channel width")
        adapter = DWConvAdapter(
            dim=dim, height=height, width=width,
            norm_type=cfg["norm_type"], kernel_size=cfg["kernel_size"],
            kernel_sizes=cfg["kernel_sizes"],
            use_spatial_gate=cfg["spatial_gating"],
            groupnorm_groups=cfg["groupnorm_groups"], norm_position=cfg["norm_position"],
            pointwise_mix=cfg["pointwise_mix"], pointwise_mix_mode=cfg["pointwise_mix_mode"],
            pointwise_mix_groups=cfg["pointwise_mix_groups"], pointwise_mix_rank=cfg["pointwise_mix_rank"],
            channel_shuffle=cfg["channel_shuffle"],
            modulation=mode == "shared_modulated",
            dropout=cfg["dropout"],
            _shared_with=banks.get(dim) if mode != "independent" else None,
        )
        adapters.append(adapter)
        banks.setdefault(dim, adapter)
    return adapters


def adapter_parameter_counts(adapters, adapter_scales):
    """Count trainable adapter Parameters once, even when shared across layers."""
    def count(parameters):
        unique = {id(p): p for p in parameters if p is not None and p.requires_grad}
        return sum(p.numel() for p in unique.values())

    filters = []
    norms = []
    modulation = []
    for adapter in adapters:
        for name in ("conv", "pointwise_conv", "pointwise_down", "pointwise_up", "gate_conv"):
            module = getattr(adapter, name, None)
            if module is not None:
                filters.extend(module.parameters())
        norms.extend(adapter.norm.parameters())
        modulation.extend([adapter.input_scale, adapter.input_shift])
    counts = {
        "adapter_filter_params": count(filters),
        "adapter_norm_params": count(norms),
        "adapter_modulation_params": count(modulation),
        "adapter_scale_params": count([adapter_scales]),
    }
    counts["adapter_params"] = sum(counts.values())
    return counts
