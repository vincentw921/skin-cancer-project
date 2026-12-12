"""Download-free configuration for the DINOv3 comparison suite."""
import math

BASELINE_DEFAULTS = {
    "linear_probe": {},
    "full_finetune": {},
    "adaptformer": {"bottleneck": 64, "dropout": 0.1, "scale": 0.1},
    "convpass": {"bottleneck": 8, "dropout": 0.1, "scale": 1.0},
    "mona": {"bottleneck": 64, "dropout": 0.1},
    "conv_adapter": {"reduction": 16, "kernel_size": 3},
    "telescopic": {"base_dim": 64, "dropout": 0.1, "scale": 0.1},
    "freqfit": {},
    "lka": {"bottleneck": 16, "kernel_size": 51, "small_kernel": 5, "dropout": 0.1},
}
BASELINE_METHODS = tuple(BASELINE_DEFAULTS)


def resolve_baseline_config(method, overrides=None):
    if method not in BASELINE_DEFAULTS:
        raise ValueError(f"Unknown baseline: {method}")
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("baseline-config must be a JSON object")
    overrides = overrides or {}
    unknown = overrides.keys() - BASELINE_DEFAULTS[method].keys()
    if unknown:
        raise ValueError(f"Unsupported {method} settings: {sorted(unknown)}")
    config = {**BASELINE_DEFAULTS[method], **overrides}
    for key, value in config.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        if key == "dropout":
            if not 0 <= value < 1:
                raise ValueError("dropout must be in [0, 1)")
        elif key == "scale":
            if value <= 0:
                raise ValueError("scale must be positive")
        elif not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
        if "kernel" in key and value % 2 != 1:
            raise ValueError(f"{key} must be odd")
    return config
