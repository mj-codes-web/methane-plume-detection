"""Download the STARCOP subset listed in configs/manifest.csv.

    python -m src.download_data --data-dir data [--workers 8] [--limit N]

Reads wv3.tif, mag1c.tif and plume.tif of each tile straight out of the 41 GB Hugging Face zip
(HTTP range requests, no full download). Resumable. Tiles land in <data-dir>/DATA/<id>/.
If configs/manifest.csv is missing it is rebuilt (1,200 stratified train tiles + all val/test).
"""
import argparse
import io
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from huggingface_hub import hf_hub_url
from remotezip import RemoteZip
from tqdm.auto import tqdm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(HERE, "configs", "manifest.csv")
REPO_ID = "isp-uv-es/starcop-taco"
FILES = ["wv3.tif", "mag1c.tif", "plume.tif"]


def zip_url():
    return hf_hub_url(REPO_ID, "starcop.zip", repo_type="dataset")


def build_manifest(n_train=1200, seed=42):
    with RemoteZip(zip_url()) as z:
        raw = z.read("METADATA/sample.parquet")
    s = pd.read_parquet(io.BytesIO(raw))
    s = s.rename(columns=lambda c: c.replace("ml:", "").replace("internal:", ""))
    train = s[s.split == "train"]
    sub = train.groupby(["has_plume", "difficulty"]).sample(frac=n_train / len(train), random_state=seed)
    m = pd.concat([sub, s[s.split != "train"]]).sort_values("current_id").reset_index(drop=True)
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    m.to_csv(MANIFEST, index=False)
    return m


def fetch_tile(cid, data_dir, local, url):
    if not hasattr(local, "z"):
        local.z = RemoteZip(url)
    z = local.z
    for f in FILES:
        name = f"DATA/{cid}/{f}"
        out = os.path.join(data_dir, name)
        size = z.getinfo(name).file_size
        if os.path.exists(out) and os.path.getsize(out) == size:
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for attempt in range(4):
            try:
                with z.open(name) as src, open(out + ".part", "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(out + ".part", out)
                break
            except Exception as e:
                if attempt == 3:
                    return cid, str(e)
                time.sleep(2 * (attempt + 1))
    return cid, None


def main():
    ap = argparse.ArgumentParser(description="Download the STARCOP subset used in this project")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N tiles (for testing)")
    a = ap.parse_args()

    m = pd.read_csv(MANIFEST) if os.path.exists(MANIFEST) else build_manifest()
    ids = m["current_id"].tolist()[: a.limit]
    url, local, failed = zip_url(), threading.local(), []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_tile, c, a.data_dir, local, url) for c in ids]
        for fu in tqdm(as_completed(futs), total=len(futs)):
            cid, err = fu.result()
            if err:
                failed.append((cid, err))
    print(f"done: {len(ids) - len(failed)}/{len(ids)} tiles OK, {len(failed)} failed {failed[:3]}")
    print(f"pass --data-dir {os.path.join(a.data_dir, 'DATA')} to src.run_training")


if __name__ == "__main__":
    main()
