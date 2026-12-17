import torch
import torch.nn.functional as F


def masked_bce_dice(logits, y, valid, pos_weight=5.0, dice_weight=1.0, eps=1.0):
    """BCE + soft Dice, computed only on valid (non no-data) pixels."""
    pw = torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)

    p = torch.sigmoid(logits) * valid
    inter = (p * y).sum()
    dice = 1 - (2 * inter + eps) / (p.sum() + y.sum() + eps)   # batch-level Dice
    return bce + dice_weight * dice, bce.detach(), dice.detach()
