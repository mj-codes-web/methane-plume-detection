import time
import torch
from tqdm.auto import tqdm
from .losses import masked_bce_dice
from .metrics import prf_iou

THRS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def train_one_epoch(model, loader, opt, scaler, device, max_batches=None, pos_weight=5.0):
    model.train()
    tot = bce_t = dice_t = 0.0
    n = 0
    for i, b in enumerate(tqdm(loader, leave=False)):
        if max_batches and i >= max_batches:
            break
        x = b["x"].to(device, non_blocking=True)
        y = b["y"].to(device, non_blocking=True)
        v = b["valid"].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        loss, bce, dice = masked_bce_dice(logits.float(), y, v, pos_weight=pos_weight)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        tot += loss.item(); bce_t += bce.item(); dice_t += dice.item(); n += 1
    return tot / n, bce_t / n, dice_t / n


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    model.eval()
    c = {t: [0, 0, 0] for t in THRS}          # tp, fp, fn
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x = b["x"].to(device)
        y = b["y"].to(device) > 0
        v = b["valid"].to(device) > 0
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(model(x).float())
        for t in THRS:
            pred = (p > t) & v
            c[t][0] += (pred & y).sum().item()
            c[t][1] += (pred & ~y).sum().item()
            c[t][2] += (~pred & y).sum().item()
    res = {}
    for t in THRS:
        pr, rc, f1, iou = prf_iou(*c[t])
        res[t] = dict(precision=pr, recall=rc, f1=f1, iou=iou)
    best_t = max(res, key=lambda t: res[t]["f1"])
    return res, best_t
