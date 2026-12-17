import json

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

N_CHANNELS = {"both": 9, "mag": 1, "wv3": 8}


class StarcopDataset(Dataset):
    """STARCOP tiles -> dict(x, y, valid, id).

    x     : float32 (C, H, W); C = 9 for channels="both" (8 standardised WV3 bands + 1 transformed mag1c),
            1 for "mag" (mag1c only), 8 for "wv3" (WV3 bands only)
    y     : float32 (1, H, W)  binary plume mask (0 outside valid pixels)
    valid : float32 (1, H, W)  1 where the pixel has data, 0 in no-data strips
    """

    def __init__(self, repo, data_dir, split, augment=False, channels="both"):
        if channels not in N_CHANNELS:
            raise ValueError(f"channels must be one of {list(N_CHANNELS)}")
        self.data_dir = data_dir
        self.augment = augment
        self.channels = channels
        m = pd.read_csv(f"{repo}/configs/manifest.csv")
        self.df = m[m.split == split].reset_index(drop=True)
        st = json.load(open(f"{repo}/configs/norm_stats.json"))
        self.mean = np.array(st["mean"], dtype=np.float32)[:, None, None]
        self.std = np.array(st["std"], dtype=np.float32)[:, None, None]
        self.clip_hi = np.array(st["clip_hi"], dtype=np.float32)[:, None, None]
        self.mag_clip = float(st["mag1c_clip"])

    def __len__(self):
        return len(self.df)

    def _read(self, cid, name):
        with rasterio.open(f"{self.data_dir}/{cid}/{name}") as s:
            return s.read()

    def __getitem__(self, i):
        cid = int(self.df.current_id[i])
        wv = self._read(cid, "wv3.tif").astype(np.float32)
        mag = self._read(cid, "mag1c.tif")[0].astype(np.float32)
        plume = self._read(cid, "plume.tif")[0] > 0

        valid = ~(wv == 0).all(axis=0)

        wv = (np.clip(wv, 0, self.clip_hi) - self.mean) / self.std
        mag = np.log1p(np.clip(mag, 0, self.mag_clip)) / np.log1p(self.mag_clip)

        x = np.concatenate([wv, mag[None]], axis=0) * valid[None]
        if self.channels == "mag":
            x = x[8:9]
        elif self.channels == "wv3":
            x = x[:8]
        y = (plume & valid)[None].astype(np.float32)
        v = valid[None].astype(np.float32)

        if self.augment:
            k = int(torch.randint(0, 4, (1,)))
            flip = bool(torch.randint(0, 2, (1,)))
            x, y, v = [np.rot90(a, k, axes=(1, 2)) for a in (x, y, v)]
            if flip:
                x, y, v = [a[:, :, ::-1] for a in (x, y, v)]

        return {
            "x": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            "y": torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)),
            "valid": torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)),
            "id": cid,
        }
