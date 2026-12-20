"""Train PLCA-CD and evaluate the validation-selected checkpoint."""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.cd_dataset import ChangeDataset
from models import PLCACD
from utils.metrics import run_epoch
from utils.misc import add_model_args, model_options, save_checkpoint, seed_all, write_json


def lr_factor(index, args):
    epoch = index + 1
    if epoch <= args.warmup_epochs:
        return epoch / args.warmup_epochs
    start = max(args.warmup_epochs, 1)
    progress = min((epoch - start) / max(args.epochs - start, 1), 1.0)
    return (1e-6 + (args.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * progress))) / args.lr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    add_model_args(parser)
    args = parser.parse_args()
    if args.epochs < 1 or args.warmup_epochs < 0 or args.lr <= 0:
        parser.error("Invalid training schedule")
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"}
    if args.resume:
        if json.loads((out / "config.json").read_text()) != config:
            parser.error("Resume requires the original arguments")
    elif any(out.iterdir()):
        parser.error("Choose an empty output directory or pass --resume")

    loaders = {
        split: DataLoader(ChangeDataset(args.data, split), batch_size=args.batch_size,
                          shuffle=split == "train", num_workers=args.workers, pin_memory=True,
                          generator=torch.Generator().manual_seed(args.seed))
        for split in ("train", "val", "test")
    }
    options = model_options(args)
    model = PLCACD(**options, pretrained=not (args.no_pretrained or args.resume),
                   pretrained_path=None if args.resume else args.pretrained_path).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: lr_factor(i, args))
    start, best = 1, -1.0
    if args.resume:
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best = state["epoch"] + 1, state["best_val_f1"]
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state_all(state["cuda"])
        for split, loader in loaders.items():
            loader.generator.set_state(state["generators"][split])
    else:
        write_json(out / "config.json", config)

    for epoch in range(start, args.epochs + 1):
        train = run_epoch(model, loaders["train"], optimizer)
        validate = epoch > 50 or epoch % 5 == 0 or epoch == args.epochs
        val = run_epoch(model, loaders["val"]) if validate else None
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], train=train, val=val)
        print(json.dumps(row), flush=True)
        write_json(out / f"epoch_{epoch:03}.json", row)
        checkpoint = dict(model=model.state_dict(), options=options, epoch=epoch, val=val)
        if val and val["F1"] > best:
            best = val["F1"]
            save_checkpoint(out / "best.pt", checkpoint)
        scheduler.step()
        save_checkpoint(out / "last.pt", dict(
            **checkpoint, best_val_f1=best, optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), python=random.getstate(), numpy=np.random.get_state(),
            torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
            generators={s: loader.generator.get_state() for s, loader in loaders.items()},
        ))

    selected = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model"])
    result = dict(best_epoch=selected["epoch"], val=selected["val"], test=run_epoch(model, loaders["test"]))
    write_json(out / "test_metrics.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
