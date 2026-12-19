"""Index image paths once and decode only requested samples."""

import hashlib
import random
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder


def read_rgb(path):
    try:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot decode image {path}: {exc}") from exc


def transform(size, augment=False):
    steps = [T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC)]
    if augment:
        steps.append(T.RandomHorizontalFlip())
    return T.Compose(
        steps
        + [T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    )


class Images(Dataset):
    def __init__(self, samples, size, augment=False):
        self.samples = samples
        self.transform = transform(size, augment)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, target = self.samples[i]
        return self.transform(read_rgb(path)), target


def index(root, expected=None):
    folder = ImageFolder(root)
    names = folder.classes
    if len(names) < 2:
        raise ValueError(f"Need at least two class folders in {root}")
    if expected is not None and set(names) != set(expected):
        raise ValueError(f"Expected classes {expected} in {root}, found {names}")
    # Keep the original detector's label order.
    classes = expected or (["real", "ai"] if names == ["ai", "real"] else names)
    mapping = [classes.index(name) for name in names]
    return classes, [(Path(path), mapping[label]) for path, label in folder.samples]


def split_data(root, seed, fraction):
    if (root / "train").is_dir() or (root / "val").is_dir():
        if not all((root / name).is_dir() for name in ("train", "val")):
            raise ValueError("Explicit splits require both train/ and val/ folders")
        classes, train = index(root / "train")
        _, val = index(root / "val", classes)
    else:
        classes, samples = index(root)
        groups = [[] for _ in classes]
        for sample in samples:
            groups[sample[1]].append(sample)
        rng = random.Random(seed)
        train, val = [], []
        for name, group in zip(classes, groups):
            if len(group) < 2:
                raise ValueError(f"Need at least two images in class {name!r} to split")
            rng.shuffle(group)
            count = min(len(group) - 1, max(1, round(len(group) * fraction)))
            val.extend(group[:count])
            train.extend(group[count:])

    # Store a compact index signature without saving local filenames.
    signature = hashlib.sha256()
    for split, samples in (("train", train), ("val", val)):
        for path, label in samples:
            relative = path.relative_to(root).as_posix()
            signature.update(f"{split}/{label}/{relative}\0".encode())
    return classes, train, val, signature.hexdigest()


def demo(root):
    """Small synthetic fixture to check training without fetching any data."""
    root.mkdir(parents=True, exist_ok=False)
    rng = random.Random(7)
    for name, channel in (("red", 0), ("blue", 2)):
        (root / name).mkdir()
        for i in range(20):
            color = [rng.randrange(60) for _ in range(3)]
            color[channel] = rng.randrange(155, 256)
            Image.new("RGB", (64, 64), tuple(color)).save(root / name / f"{i}.png")
