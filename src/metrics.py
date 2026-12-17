def prf_iou(tp, fp, fn, eps=1e-9):
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    f1 = 2 * p * r / (p + r + eps)
    iou = tp / (tp + fp + fn + eps)
    return p, r, f1, iou
