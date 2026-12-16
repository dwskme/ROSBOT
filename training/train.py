import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from model.unet import UNet
from transforms import get_transforms
from utils import LaneDataset, dice_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net lane segmentation model.")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("lane_unet.pth"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    full_ds = LaneDataset(
        image_dir=str(args.data_dir / "images"),
        mask_dir=str(args.data_dir / "masks"),
        transforms=get_transforms(),
    )
    val_size = max(1, int(len(full_ds) * args.val_split)) if len(full_ds) > 1 else 0
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": use_amp}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs) if val_size > 0 else None

    model = UNet().to(device)
    criterion_bce = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device, non_blocking=use_amp), masks.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                preds = model(imgs)
                loss = 0.5 * criterion_bce(preds, masks) + 0.5 * dice_loss(preds, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()

        avg_train = train_loss / max(len(train_loader), 1)
        metric_loss = avg_train

        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for imgs, masks in val_loader:
                    imgs, masks = imgs.to(device, non_blocking=use_amp), masks.to(device, non_blocking=use_amp)
                    preds = model(imgs)
                    val_loss += (0.5 * criterion_bce(preds, masks) + 0.5 * dice_loss(preds, masks)).item()
            avg_val = val_loss / max(len(val_loader), 1)
            metric_loss = avg_val
            print(f"Epoch {epoch}/{args.epochs} — train_loss: {avg_train:.4f} | val_loss: {avg_val:.4f}")
        else:
            print(f"Epoch {epoch}/{args.epochs} — train_loss: {avg_train:.4f}")

        if metric_loss < best_loss:
            best_loss = metric_loss
            torch.save(model.state_dict(), args.output)

    print(f"Best model saved to {args.output} (loss={best_loss:.4f})")


if __name__ == "__main__":
    main()
