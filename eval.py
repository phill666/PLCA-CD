"""Evaluate the best checkpoint on one split."""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from datasets.cd_dataset import ChangeDataset
from models import PLCACD
from utils.metrics import run_epoch
from utils.misc import seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    seed_all(42)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = PLCACD(pretrained=False, **checkpoint["options"])
    model.load_state_dict(checkpoint["model"])
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(ChangeDataset(args.data, args.split), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=True)
    with torch.inference_mode():
        print(json.dumps(run_epoch(model, loader), indent=2))


if __name__ == "__main__":
    main()
