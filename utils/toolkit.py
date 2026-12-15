import hashlib
import json
import random
from contextlib import nullcontext

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()


def count_parameters(params):
    return sum(p.numel() for p in params)


def config_hash(args):
    keep = {k: v for k, v in args.items() if k not in ('device', 'log_dir', 'config')}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:12]
