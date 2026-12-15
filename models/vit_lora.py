"""ViT backbone with task-shared LoRA adapters on attn.qkv and attn.proj.

W = W0 + B A * (alpha / rank); A is Kaiming-uniform, B is zeros.
"""
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

import timm


class LoRALinear(nn.Module):
    """Task-shared LoRA: one (A, B) pair. W = W0 + B A * (alpha / rank)."""

    def __init__(self, linear: nn.Linear, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        in_features = linear.in_features
        out_features = linear.out_features

        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = alpha / rank

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    def extra_repr(self) -> str:
        rank = self.lora_A.shape[0]
        return (f"in={self.in_features}, out={self.out_features}, "
                f"rank={rank}, scaling={self.scaling:.4f}")


def inject_lora(model: nn.Module, rank: int = 4, alpha: float = 1.0,
                target_modules: Optional[List[str]] = None) -> Tuple[nn.Module, int]:
    """Replace targeted nn.Linear layers (name suffixes, default attn.qkv + attn.proj) with LoRALinear."""
    if target_modules is None:
        target_modules = ["attn.qkv", "attn.proj"]
    replacements = []
    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        for target in target_modules:
            if full_name == target or full_name.endswith("." + target):
                parts = full_name.split(".")
                parent = model
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                replacements.append((parent, parts[-1], module))
                break
    for parent, attr, linear in replacements:
        setattr(parent, attr, LoRALinear(linear, rank=rank, alpha=alpha))
    return model, len(replacements)


def get_lora_params(model: nn.Module) -> List[nn.Parameter]:
    params = []
    for module in model.modules():
        if isinstance(module, LoRALinear):
            params += [module.lora_A, module.lora_B]
    return params


def lora_roles(model, params):
    """'A' / 'B' for each entry of get_lora_params(model)."""
    ids = {}
    for m in model.modules():
        if isinstance(m, LoRALinear):
            ids[id(m.lora_A)] = 'A'; ids[id(m.lora_B)] = 'B'
    return [ids[id(p)] for p in params]


def freeze_non_lora(model: nn.Module) -> int:
    lora_ids = set()
    for m in model.modules():
        if isinstance(m, LoRALinear):
            lora_ids.update(id(p) for p in [m.lora_A, m.lora_B])
    n_frozen = 0
    for p in model.parameters():
        if id(p) not in lora_ids:
            p.requires_grad_(False)
            n_frozen += 1
    return n_frozen


def load_backbone(model_name, device, lora_rank, lora_alpha):
    """timm ViT without classification head (num_classes=0), LoRA injected, eval mode, on `device`."""
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    if lora_rank > 0:
        model, n_lora = inject_lora(model, rank=lora_rank, alpha=lora_alpha)
        print(f"[load_backbone] LoRA rank {lora_rank} alpha {lora_alpha:g} on {n_lora} layers, "
              f"{sum(p.numel() for p in get_lora_params(model)):,} adapter params")
    model.eval()
    model.to(device)
    with torch.no_grad():   # the reference implementation runs this forward pass (feature-dim probe); kept for identical state
        model(torch.zeros(1, 3, 224, 224, device=device))
    return model
