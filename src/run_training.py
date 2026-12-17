"""Train the U-Net (reproduces the released run's settings; needs a CUDA GPU).

    python -m src.run_training --data-dir data/DATA --out checkpoints [--epochs 30]

--data-dir is the folder that contains the per-tile directories (<data-dir>/<id>/wv3.tif ...).
Writes best.pt (best validation pixel F1), last.pt (for resuming) and train_history.json to --out.
Re-running the same command resumes from last.pt.
"""
import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from .dataset import StarcopDataset
from .model import build_model
from .train import evaluate, train_one_epoch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description="Train the methane plume U-Net")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--run-epochs", type=int, default=None, help="max epochs per invocation (then re-run to resume)")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--pos-weight", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=None, help="limit batches per epoch (smoke test)")
    ap.add_argument("--channels", choices=["both", "mag", "wv3"], default="both",
                    help="input channels: both (8 WV3 + mag1c), mag (mag1c only), wv3 (WV3 only)")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (the training loop uses CUDA mixed precision).")
    device = "cuda"
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)

    train_dl = DataLoader(StarcopDataset(HERE, a.data_dir, "train", augment=True, channels=a.channels), batch_size=a.batch_size,
                          shuffle=True, num_workers=a.workers, pin_memory=True)
    val_dl = DataLoader(StarcopDataset(HERE, a.data_dir, "validation", augment=False, channels=a.channels), batch_size=a.batch_size,
                        shuffle=False, num_workers=a.workers, pin_memory=True)

    model = build_model(in_channels={"both": 9, "mag": 1, "wv3": 8}[a.channels]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda")

    start, best_f1, best_epoch, history = 0, 0.0, -1, []
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best_f1, best_epoch, history = ck["epoch"] + 1, ck["best_f1"], ck["best_epoch"], ck["history"]
        print(f"resumed from epoch {start} (best val F1 {best_f1:.3f} at epoch {best_epoch})")

    end = min(start + a.run_epochs, a.epochs) if a.run_epochs else a.epochs
    for epoch in range(start, end):
        t0 = time.time()
        loss, bce, dice = train_one_epoch(model, train_dl, opt, scaler, device,
                                          max_batches=a.max_batches, pos_weight=a.pos_weight)
        res, thr = evaluate(model, val_dl, device, max_batches=a.max_batches)
        sched.step()
        m = res[thr]
        history.append(dict(epoch=epoch + 1, loss=loss, bce=bce, dice_loss=dice, thr=thr, **m))
        improved = m["f1"] > best_f1
        if improved:
            best_f1, best_epoch = m["f1"], epoch + 1
            torch.save(dict(model=model.state_dict(), thr=thr, epoch=epoch + 1, val=m, channels=a.channels),
                       os.path.join(a.out, "best.pt"))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch, best_f1=best_f1,
                        best_epoch=best_epoch, history=history), last)
        json.dump(history, open(os.path.join(a.out, "train_history.json"), "w"), indent=2)
        print(f"epoch {epoch + 1:2d} | loss {loss:.3f} | val@{thr}: P {m['precision']:.3f} R {m['recall']:.3f} "
              f"F1 {m['f1']:.3f} IoU {m['iou']:.3f} {'*best*' if improved else ''} | {time.time() - t0:.0f}s",
              flush=True)
        if epoch + 1 - best_epoch >= a.patience:
            print(f"early stopping: no improvement for {a.patience} epochs")
            break
    print(f"best val F1 {best_f1:.3f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
