# models/lora.py
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Wraps a pretrained nn.Linear with a frozen base and a trainable low-rank adapter:
    y = base(x) + scaling * (x @ A^T) @ B^T
    """

    def __init__(self, base_linear: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        self.base = base_linear
        for param in self.base.parameters():
            param.requires_grad = False

        self.rank = rank
        self.alpha = rank if alpha is None else alpha
        self.scaling = self.alpha / self.rank

        self.lora_A = nn.Parameter(torch.empty(rank, base_linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return out + lora_out


class LoRAFusedQKVLinear(nn.Module):
    """
    Wraps a fused qkv projection and applies LoRA only to the Q and V slices.

    timm ViT and iBOT use one Linear with out_features = 3 * hidden_dim
    instead of separate q_proj/k_proj/v_proj modules. This wrapper keeps the
    frozen base projection intact and adds low-rank deltas to the first and
    third output chunks, matching the Q/V-only convention used elsewhere.
    """

    def __init__(self, base_linear: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        if base_linear.out_features % 3 != 0:
            raise ValueError("Fused qkv Linear must have out_features divisible by 3.")

        self.base = base_linear
        for param in self.base.parameters():
            param.requires_grad = False

        self.rank = rank
        self.alpha = rank if alpha is None else alpha
        self.scaling = self.alpha / self.rank
        self.qv_features = base_linear.out_features // 3

        self.q_lora_A = nn.Parameter(torch.empty(rank, base_linear.in_features))
        self.q_lora_B = nn.Parameter(torch.zeros(self.qv_features, rank))
        self.v_lora_A = nn.Parameter(torch.empty(rank, base_linear.in_features))
        self.v_lora_B = nn.Parameter(torch.zeros(self.qv_features, rank))
        nn.init.kaiming_uniform_(self.q_lora_A, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_lora_A, a=math.sqrt(5))

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    @property
    def bias(self):
        return self.base.bias

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        q_delta = F.linear(F.linear(x, self.q_lora_A), self.q_lora_B) * self.scaling
        v_delta = F.linear(F.linear(x, self.v_lora_A), self.v_lora_B) * self.scaling
        q, k, v = out.chunk(3, dim=-1)
        return torch.cat((q + q_delta, k, v + v_delta), dim=-1)


def apply_lora_to_qv(layers, rank: int) -> None:
    """
    Replaces the q_proj and v_proj of every attention block in `layers` with a
    LoRALinear adapter of the given rank.
    """
    for layer in layers:
        layer.attention.q_proj = LoRALinear(layer.attention.q_proj, rank)
        layer.attention.v_proj = LoRALinear(layer.attention.v_proj, rank)


def apply_lora_to_fused_qv(layers, rank: int) -> None:
    """
    Applies Q/V-only LoRA to ViT-style blocks with a fused `attn.qkv` Linear.
    """
    for layer in layers:
        layer.attn.qkv = LoRAFusedQKVLinear(layer.attn.qkv, rank)


def apply_lora_to_qv_swin(stages, rank: int) -> None:
    """
    Swin/Swinv2 variant of `apply_lora_to_qv`: each block's attention module
    nests its query/value projections one level deeper, under
    `.attention.self`, instead of `.attention.q_proj`/`.attention.v_proj`
    directly. `stages` is `Swinv2Model.encoder.layers` (one `Swinv2Stage`
    per resolution stage, each holding a `.blocks` ModuleList).
    """
    for stage in stages:
        for block in stage.blocks:
            block.attention.self.query = LoRALinear(block.attention.self.query, rank)
            block.attention.self.value = LoRALinear(block.attention.self.value, rank)


def lora_state_dict(module: nn.Module) -> dict:
    """Collects the trainable LoRA A/B tensors keyed by their qualified module path."""
    state = {}
    for name, sub in module.named_modules():
        if isinstance(sub, LoRALinear):
            state[f"{name}.lora_A"] = sub.lora_A.detach().cpu()
            state[f"{name}.lora_B"] = sub.lora_B.detach().cpu()
        elif isinstance(sub, LoRAFusedQKVLinear):
            state[f"{name}.q_lora_A"] = sub.q_lora_A.detach().cpu()
            state[f"{name}.q_lora_B"] = sub.q_lora_B.detach().cpu()
            state[f"{name}.v_lora_A"] = sub.v_lora_A.detach().cpu()
            state[f"{name}.v_lora_B"] = sub.v_lora_B.detach().cpu()
    return state


def load_lora_state_dict(module: nn.Module, state_dict: dict) -> None:
    """Loads LoRA A/B tensors saved by `lora_state_dict` back into `module`."""
    submodules = dict(module.named_modules())
    for key, tensor in state_dict.items():
        module_name, param_name = key.rsplit(".", 1)
        getattr(submodules[module_name], param_name).data.copy_(tensor)
