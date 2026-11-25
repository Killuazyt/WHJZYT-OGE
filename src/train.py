import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .boundary import soft_target
from .dataset import CroplandDataset, RGB_BANDS, fit_normalization, load_split
from .infer import DEFAULT_CONFIG, configure_backend, device_for, logit_cutoff, read_checkpoint
from .model import ARCHITECTURE, PRETRAINED, ROOT, S2BFieldNet


def segmentation_loss(logits, mask):
    target = mask[:, None].float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.float().sigmoid()
    dims = (1, 2, 3)
    dice = (2 * (probability * target).sum(dims) + 1) / (probability.sum(dims) + target.sum(dims) + 1)
    return bce + (1 - dice.mean())


def learning_rate(epoch, cfg):
    warmup, epochs, base, minimum = (cfg[key] for key in ("warmup_epochs", "epochs", "lr", "minimum_lr"))
    if epoch <= warmup:
        return base * epoch / warmup
    cosine_epochs = epochs - warmup
    progress = 1.0 if cosine_epochs == 1 else (epoch - warmup - 1) / (cosine_epochs - 1)
    return minimum + (base - minimum) * (1 + math.cos(math.pi * progress)) / 2


def train_epoch(model, loader, optimizer, scaler, device, cfg):
    model.train()
    loss_sum, updates = 0.0, 0
    for image, mask in loader:
        image, mask = image.to(device), mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            logits, edge, coarse = model(image, boundary_aux=True)
            edge_target = soft_target(mask, edge.shape[-2:])
            coarse_target = F.interpolate(mask[:, None].float(), size=coarse.shape[-2:], mode="area")[:, 0]
            loss = (segmentation_loss(logits, mask)
                    + cfg["coarse_loss_weight"] * segmentation_loss(coarse.float(), coarse_target)
                    + cfg["boundary_loss_weight"] * segmentation_loss(edge.float(), edge_target))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        scale = scaler.get_scale()
        try:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"], error_if_nonfinite=True)
        except RuntimeError:
            scaler.update()
            if not scaler.is_enabled() or scaler.get_scale() >= scale:
                raise
        else:
            scaler.step(optimizer)
            scaler.update()
            updates += 1
        loss_sum += loss.item() * len(image)
    if updates == 0:
        raise FloatingPointError("No optimizer update completed this epoch")
    return loss_sum / len(loader.dataset)


@torch.inference_mode()
def validate(model, loader, device, cutoff):
    model.eval()
    counts = torch.zeros(4, dtype=torch.long, device=device)
    for image, mask in loader:
        logits = model(image.to(device))[:, 0]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite validation logits")
        predicted, truth = logits >= cutoff, mask.to(device).bool()
        counts += torch.stack(((predicted & truth).sum(), (predicted & ~truth).sum(),
                               (~predicted & truth).sum(), (~predicted & ~truth).sum()))
    tp, fp, fn, tn = counts.tolist()
    fg = tp / max(tp + fp + fn, 1)
    bg = tn / max(tn + fp + fn, 1)
    return {"miou": (fg + bg) / 2, "foreground_iou": fg, "background_iou": bg}


def main():
    parser = argparse.ArgumentParser(description="Train or fine-tune S2B-FieldNet")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config/train.json")
    parser.add_argument("--split", type=Path, default=ROOT / "config/split.json")
    parser.add_argument("--checkpoint", type=Path, help="Fine-tune from an existing segmentation checkpoint")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    for name in ("epochs", "batch-size", "workers", "warmup-epochs"):
        parser.add_argument(f"--{name}", type=int)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("epochs", "batch_size", "workers", "warmup_epochs"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if (not 0 <= cfg["warmup_epochs"] < cfg["epochs"] or cfg["batch_size"] < 1 or cfg["workers"] < 0
            or not 0 < cfg["minimum_lr"] <= cfg["lr"]):
        parser.error("Invalid epochs, warmup, batch size, workers or learning rate")

    inference = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    configure_backend(inference["inference_backend"])
    cutoff = logit_cutoff(inference["threshold"])
    device = device_for(args.device)
    torch.set_num_threads(4)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train, val = load_split(args.data_root, args.split)
    if args.checkpoint is None:
        stats = fit_normalization(pair.image for pair in train)
        model = S2BFieldNet(pretrained=PRETRAINED)
    else:
        checkpoint = read_checkpoint(args.checkpoint)
        stats = checkpoint["normalization"]
        model = S2BFieldNet()
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        del checkpoint
    model.to(device)
    amp = device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, init_scale=cfg["amp_initial_scale"], enabled=amp)
    val_loader = DataLoader(CroplandDataset(val, stats), batch_size=1, num_workers=cfg["workers"],
                            pin_memory=amp, generator=torch.Generator().manual_seed(seed))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    best_score = -1.0

    for epoch in range(1, cfg["epochs"] + 1):
        optimizer.param_groups[0]["lr"] = learning_rate(epoch, cfg)
        dataset = CroplandDataset(train, stats, seed=seed, epoch=epoch)
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        loader = DataLoader(dataset, batch_size=cfg["batch_size"], num_workers=cfg["workers"], sampler=order,
                            pin_memory=amp, generator=torch.Generator().manual_seed(seed + epoch))
        loss = train_epoch(model, loader, optimizer, scaler, device, cfg)
        metrics = validate(model, val_loader, device, cutoff)
        score = metrics["miou"]
        print(f"epoch={epoch}/{cfg['epochs']} loss={loss:.6f} val_mIoU={score:.6f}", flush=True)
        if score > best_score:
            best_score = score
            snapshot = {"architecture": ARCHITECTURE, "model_state_dict": model.state_dict(),
                        "rgb_bands": list(RGB_BANDS), "normalization": stats,
                        "epoch": epoch, "metrics": metrics, **inference}
            temporary = args.output_dir / "best.pt.tmp"
            torch.save(snapshot, temporary)
            temporary.replace(args.output_dir / "best.pt")


if __name__ == "__main__":
    main()
