"""Paired change detection with deterministic split and tile ordering."""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

TILE = 256
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def augment(a, b, mask):
    images = [a, b, mask]
    for flip in (TF.hflip, TF.vflip):
        if random.random() > 0.5:
            images = [flip(image) for image in images]
    side = round(TILE * (1 + random.random() * (1.2 - 1)))
    left = random.randrange(side - TILE + 1)
    top = random.randrange(side - TILE + 1)
    box = (left, top, left + TILE, top + TILE)
    resized = []
    for image in images:
        mode = Image.Resampling.NEAREST if image.mode == "L" else Image.Resampling.BICUBIC
        resized.append(image.resize((side, side), mode).crop(box))
    a, b, mask = resized
    if random.random() > 0:
        blur = ImageFilter.GaussianBlur(random.random())
        a, b = a.filter(blur), b.filter(blur)
    return a, b, mask


def image_index(folder):
    files = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in EXTENSIONS and path.is_file():
            if path.stem in files:
                raise ValueError(f"Ambiguous stem in {folder}: {path.stem}")
            files[path.stem] = path
    return files


class ChangeDataset(Dataset):
    def __init__(self, root, split):
        root = Path(root)
        if (root / "Real/subset").is_dir():
            root = root / "Real/subset"
        base = root / split if (root / split).is_dir() else root
        labels = next((base / d for d in ("label", "OUT", "GT", "labels")
                       if (base / d).is_dir()), None)
        if labels is None:
            raise FileNotFoundError(f"Missing masks in {base}")
        images = [image_index(folder) for folder in (base / "A", base / "B", labels)]
        listing = root / "list" / f"{split}.txt"
        if listing.is_file():
            lines = listing.read_text(encoding="utf-8-sig").splitlines()
            names = [Path(line.split()[0]).stem for line in lines if line.strip()]
        elif base != root:
            names = list(images[0])
        else:
            raise FileNotFoundError(f"Missing split list: {listing}")
        if not names or len(names) != len(set(names)):
            raise ValueError(f"Empty split or repeated samples: {split}")
        self.training = split == "train"
        self.items = []
        for name in names:
            paths = tuple(index[name] for index in images)
            with Image.open(paths[0]) as image:
                size = width, height = image.size
            if width % TILE or height % TILE:
                raise ValueError(f"Expected multiples of {TILE}: {paths[0]}")
            for y in range(0, height, TILE):
                for x in range(0, width, TILE):
                    self.items.append((paths, size, (x, y, x + TILE, y + TILE)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        paths, size, box = self.items[index]
        tiles = []
        for path, mode in zip(paths, ("RGB", "RGB", "L")):
            with Image.open(path) as image:
                if image.size != size:
                    raise ValueError(f"Misaligned pair: {path}")
                tiles.append(image.convert(mode).crop(box))
        a, b, mask = tiles
        values = np.asarray(mask)
        if values.max() > 1:
            mask = Image.fromarray((values >= 128).astype(np.uint8))
        if self.training:
            a, b, mask = augment(a, b, mask)
        first, second = [TF.normalize(TF.to_tensor(im), [0.5]*3, [0.5]*3) for im in (a, b)]
        return first, second, torch.from_numpy(np.array(mask)).long()
