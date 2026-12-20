import json
import random

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)


def add_model_args(parser):
    for name in ("baseline-m0", "no-local", "no-coarse", "no-spatial-gate", "no-progup", "no-ds"):
        parser.add_argument("--" + name, action="store_true")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--pretrained-path", help="Official offline backbone safetensors")
    weights.add_argument("--no-pretrained", action="store_true")


def model_options(args):
    return {name: getattr(args, name) for name in (
        "baseline_m0", "no_local", "no_coarse", "no_spatial_gate", "no_progup", "no_ds"
    )}


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
