"""Train, resume, evaluate and use an image classifier."""

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from images import Images, demo, index, read_rgb, split_data, transform

BACKBONES = {
    "mobile": "mobilenetv3_small_100",
    "convnext": "convnextv2_base.fcmae_ft_in22k_in1k_384",
}
SIZES = {"tiny": 64, "mobile": 160, "convnext": 384}


def choose_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        if (
            not torch.cuda.is_available()
            or (device.index or 0) >= torch.cuda.device_count()
        ):
            raise ValueError(f"{name} is unavailable. Try --device cpu")
    elif device.type == "mps":
        if not torch.backends.mps.is_available() or device.index not in (None, 0):
            raise ValueError(f"{name} is unavailable. Try --device cpu")
    elif name != "cpu":
        raise ValueError("Choose auto, cpu, mps, cuda or cuda:N")
    return device


def build_model(name, count, pretrained=False):
    if name == "tiny":
        blocks = []
        channels = 3
        for width in (16, 32, 64):
            blocks.extend(
                [
                    nn.Conv2d(channels, width, 3, stride=2, padding=1),
                    nn.GroupNorm(4, width),
                    nn.SiLU(),
                ]
            )
            channels = width
        return nn.Sequential(
            *blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, count)
        )

    import timm

    return timm.create_model(BACKBONES[name], pretrained=pretrained, num_classes=count)


def make_optimizer(model, cfg):
    lr = cfg["lr"]
    if not cfg["pretrained"]:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    head = model.get_classifier()
    if cfg["freeze"]:
        model.requires_grad_(False)
        head.requires_grad_(True)
        return torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW(
        [{"params": backbone, "lr": lr / 10}, {"params": head.parameters()}],
        lr=lr,
        weight_decay=0.05,
    )


def batches(samples, cfg, args, device, train=False):
    data = Images(samples, cfg["size"], augment=train)
    return DataLoader(
        data,
        batch_size=args.batch,
        shuffle=train,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )


@torch.inference_mode()
def evaluate(model, loader, device, classes):
    model.eval()
    correct = torch.zeros(len(classes), dtype=torch.long)
    counts = torch.zeros_like(correct)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        counts += torch.bincount(y, minlength=len(classes))
        correct += torch.bincount(y[pred == y], minlength=len(classes))
    recall = (correct / counts).tolist()
    return {
        "accuracy": correct.sum().item() / counts.sum().item(),
        "recall": dict(zip(classes, recall)),
        "samples": counts.sum().item(),
    }


def save(path, state):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != 1:
        raise ValueError("Expected a checkpoint from this trainer")
    return state


def train(args, device):
    if args.output.resolve().is_relative_to(args.data.resolve()):
        raise ValueError("Keep --output outside the image directory")
    last = args.output / "last.pt"
    best = args.output / "best.pt"
    state = load(last) if args.resume else None
    if state:
        cfg = state["config"]
        if not best.exists():
            raise ValueError("Resume requires best.pt and last.pt from the same run")
        if args.epochs <= state["epoch"]:
            raise ValueError("--epochs must exceed the last completed epoch")
    else:
        if last.exists() or best.exists():
            raise ValueError("Run exists. Use --resume or a different --output")
        cfg = {
            k: getattr(args, k)
            for k in (
                "model",
                "pretrained",
                "freeze",
                "seed",
                "val_fraction",
                "ema",
                "mixup",
            )
        }
        cfg["size"] = args.size or SIZES[args.model]
        cfg["lr"] = args.lr or (3e-4 if args.pretrained else 1e-3)
        if args.model == "tiny" and args.pretrained:
            raise ValueError("Pretrained weights require --model mobile or convnext")
        if args.freeze and not args.pretrained:
            raise ValueError("--freeze requires --pretrained")
    classes, training, val, signature = split_data(
        args.data, cfg["seed"], cfg["val_fraction"]
    )
    if state and (state["classes"] != classes or state["split"] != signature):
        raise ValueError("The classes or split changed. Start a new run")
    print(
        f"{device} | {cfg['model']} | {cfg['size']}px | classes={classes} | "
        f"train={len(training)} val={len(val)}",
        flush=True,
    )
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg["model"], len(classes), cfg["pretrained"] and not state)
    if state:
        model.load_state_dict(state["model"])
    model.to(device)
    if cfg["model"] == "convnext" and not cfg["freeze"]:
        model.set_grad_checkpointing(True)
    optimizer = make_optimizer(model, cfg)
    ema = (
        AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg["ema"]))
        if cfg["ema"]
        else None
    )
    start, best_acc = 0, -1
    if state:
        optimizer.load_state_dict(state["optimizer"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        start, best_acc = state["epoch"], state["best_accuracy"]
        del state
    train_loader = batches(training, cfg, args, device, train=True)
    val_loader = batches(val, cfg, args, device)
    args.output.mkdir(exist_ok=True, parents=True)
    metadata = {"format": 1, "config": cfg, "classes": classes, "split": signature}
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(start + 1, args.epochs + 1):
        torch.manual_seed(cfg["seed"] + epoch)
        model.train(not cfg["freeze"])
        if cfg["freeze"]:
            model.get_classifier().train()
        total_loss = torch.zeros((), device=device)
        optimizer.zero_grad(set_to_none=True)
        group_size = args.batch * args.accumulate
        for i, (x, y) in enumerate(train_loader):
            if i % args.accumulate == 0:
                group_samples = min(group_size, len(training) - i * args.batch)
            # The last batch may contain only one image. Keep BatchNorm's running stats.
            singleton = len(y) == 1 and cfg["model"] == "mobile" and not cfg["freeze"]
            if singleton:
                model.eval()
            if cfg["mixup"] and len(y) > 1:
                alpha = cfg["mixup"]
                lam = torch.distributions.Beta(alpha, alpha).sample().item()
                order = torch.randperm(len(y))
                x = x * lam + x[order] * (1 - lam)
                y = nn.functional.one_hot(y, len(classes)).float()
                y = y * lam + y[order] * (1 - lam)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_amp
                else nullcontext()
            ):
                loss = loss_fn(model(x), y)
            # Weight partial batches by their actual share of this optimizer step.
            (loss * (len(y) / group_samples)).backward()
            if (i + 1) % args.accumulate == 0 or i + 1 == len(train_loader):
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update_parameters(model)
            if singleton:
                model.train()
            total_loss += loss.detach() * len(y)
        candidate = ema.module if ema is not None else model
        metrics = evaluate(candidate, val_loader, device, classes)
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "loss": total_loss.item() / len(training),
                    "validation": metrics,
                }
            ),
            flush=True,
        )
        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            save(
                best,
                dict(
                    metadata, epoch=epoch, model=candidate.state_dict(), metrics=metrics
                ),
            )
        save(
            last,
            dict(
                metadata,
                epoch=epoch,
                model=model.state_dict(),
                best_accuracy=best_acc,
                optimizer=optimizer.state_dict(),
                ema=ema.state_dict() if ema else None,
            ),
        )


def inference(args, device):
    state = load(args.checkpoint)
    cfg, classes = state["config"], state["classes"]
    state_signature = state["split"]
    model = build_model(cfg["model"], len(classes))
    model.load_state_dict(state["model"])
    del state
    model.to(device).eval()
    if args.command == "predict":
        x = transform(cfg["size"])(read_rgb(args.image))
        with torch.inference_mode():
            probs = model(x.unsqueeze(0).to(device)).softmax(1)[0].tolist()
        result = {
            "prediction": classes[probs.index(max(probs))],
            "scores": dict(zip(classes, probs)),
        }
    else:
        if args.held_out:
            _, val = index(args.held_out, classes)
        else:
            names, _, val, signature = split_data(
                args.data, cfg["seed"], cfg["val_fraction"]
            )
            if names != classes or signature != state_signature:
                raise ValueError(
                    "The validation split changed. Use --held-out for a new test set"
                )
        result = evaluate(model, batches(val, cfg, args, device), device, classes)
    print(json.dumps(result, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("demo", help="Create a small synthetic dataset")
    fixture.add_argument("directory", type=Path)
    fit = commands.add_parser("train", help="Train or resume a classifier")
    fit.add_argument(
        "--accumulate", type=int, default=1, help="Mini-batches per optimizer step"
    )
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--output", type=Path, default=Path("runs/default"))
    fit.add_argument(
        "--epochs", type=int, default=5, help="Total epochs including resumed ones"
    )
    fit.add_argument(
        "--resume", action="store_true", help="Load last.pt and its saved settings"
    )
    recipe = fit.add_argument_group("New runs only", "Resume restores these settings.")
    recipe.add_argument("--model", choices=SIZES, default="tiny")
    recipe.add_argument("--size", type=int, help="Square image side in pixels")
    recipe.add_argument(
        "--pretrained", action="store_true", help="Download ImageNet weights"
    )
    recipe.add_argument(
        "--freeze",
        action="store_true",
        help="Train only the pretrained model's classifier",
    )
    recipe.add_argument("--val-fraction", type=float, default=0.2)
    recipe.add_argument("--seed", type=int, default=42)
    recipe.add_argument("--lr", type=float, help="Learning rate for the classifier")
    recipe.add_argument(
        "--ema", type=float, default=0, help="Weight averaging decay, 0 disables"
    )
    recipe.add_argument(
        "--mixup", type=float, default=0, help="Mixup alpha, 0 disables"
    )
    val = commands.add_parser("evaluate", help="Score a checkpoint on labeled images")
    source = val.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--data", type=Path, help="Reconstruct the original validation split"
    )
    source.add_argument(
        "--held-out", type=Path, help="Separate directory of class folders"
    )
    pred = commands.add_parser("predict", help="Classify one image")
    pred.add_argument("image", type=Path)
    for sub in (pred, val):
        sub.add_argument(
            "--checkpoint", type=Path, default=Path("runs/default/best.pt")
        )
    for sub in (fit, val):
        sub.add_argument("--batch", type=int, default=4)
        sub.add_argument("--workers", type=int, default=0)
    for sub in (fit, val, pred):
        sub.add_argument(
            "--device", default="auto", help="auto, cpu, cuda, cuda:N or mps"
        )
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            demo(args.directory)
            return
        if args.command in ("train", "evaluate") and (
            args.batch < 1 or args.workers < 0
        ):
            parser.error("Batch must be positive and workers nonnegative")
        device = choose_device(args.device)
        if device.type == "cuda":
            torch.cuda.set_device(device.index or 0)
        if args.command == "train":
            if args.accumulate < 1:
                parser.error("--accumulate must be positive")
            if args.epochs < 1 or (args.size is not None and args.size < 32):
                parser.error("Use at least one epoch and an image size of at least 32")
            if not 0 < args.val_fraction < 1 or not 0 <= args.ema < 1:
                parser.error("Use 0 < val-fraction < 1 and 0 <= ema < 1")
            if not 0 <= args.mixup < math.inf or (
                args.lr is not None and not 0 < args.lr < math.inf
            ):
                parser.error("Mixup must be nonnegative and learning rate positive")
            train(args, device)
        else:
            inference(args, device)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
