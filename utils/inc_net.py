"""Networks: the packed main ViT (subnetwork masks over shared LoRA entries) and the small router ViTs."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm

from models.vit_lora import freeze_non_lora, get_lora_params, load_backbone
from utils.toolkit import seed_all


@dataclass
class NetConfig:
    seed: int = 0
    model: str = "vit_base_patch16_224.augreg_in21k"
    device: str = "cuda"
    classes_per_task: int = 20
    epochs0: int = 20
    lr0: float = 3e-4
    batch: int = 16
    eval_batch: int = 16
    lora_rank: int = 64
    lora_alpha: float = 16.
    num_workers: int = 0   # DataLoader workers; pin_memory stays False


def initialize(cfg):
    """Seeded backbone + LoRA (and a throwaway linear head, created for an identical RNG stream)."""
    seed_all(cfg.seed)
    model = load_backbone(cfg.model, cfg.device, cfg.lora_rank, cfg.lora_alpha)
    freeze_non_lora(model)
    head = nn.Linear(model.num_features, cfg.classes_per_task).to(cfg.device)
    return model, head, get_lora_params(model)


class CosineHead(nn.Module):
    """Cosine-softmax head: logits = scale * cos(f, w_c)."""
    def __init__(self, dim, k, scale=10.):
        super().__init__()
        self.w = nn.Parameter(torch.randn(k, dim) * .01); self.scale = scale

    def forward(self, f):
        f = F.normalize(f, dim=1)
        return self.scale * f @ F.normalize(self.w, dim=1).T


class Views(Dataset):
    def __init__(self, dataset, rows):
        self.dataset, self.rows = dataset, list(map(int, rows))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        x, y = self.dataset[self.rows[index]]
        return x, x, y


@torch.no_grad()
def extract(model, dataset, rows, cfg, desc):
    model.eval()
    loader = DataLoader(Subset(dataset, np.asarray(rows, dtype=np.int64).tolist()), batch_size=cfg.eval_batch,
                        shuffle=False, num_workers=cfg.num_workers, pin_memory=False)
    features = []
    for images, _ in tqdm(loader, desc=desc, leave=False):
        features.append(model(images.to(cfg.device)).float().cpu())
    return torch.cat(features).cpu()


def masked_call(params, active, fn):
    """Run fn with only the entries in `active` (all other LoRA entries set to 0)."""
    backups = [p.detach().clone() for p in params]
    try:
        with torch.no_grad():
            for p, m in zip(params, active): p.data.mul_(m.to(p.device))
        return fn()
    finally:
        with torch.no_grad():
            for p, b in zip(params, backups): p.data.copy_(b)


def reset_free(params, used, initial):
    """Restore every free (unclaimed) entry to its initial value."""
    with torch.no_grad():
        for p, m, z in zip(params, used, initial):
            p.data.copy_(torch.where(m, p.data, z.to(p.device)))


def skip_loader_seeds(n):
    """Advance the global torch RNG exactly as n calls of extract() do: wrapping a DataLoader in tqdm and iterating it
    each draw one int64 from the global generator. Used where the reference implementation ran a feature pass whose
    output the released method does not need, so that the next random draw (the continual routers' head initialisation)
    and therefore every reported number is reproduced bit-exactly."""
    for _ in range(n):
        for _ in tqdm(DataLoader(Subset([], []), batch_size=1, shuffle=False, num_workers=0, pin_memory=False), leave=False):
            pass
