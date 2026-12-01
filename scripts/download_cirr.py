import os
import time
import zipfile
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from pathlib import Path

session = requests.Session()
retries = Retry(total=5, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retries))
session.mount("http://", HTTPAdapter(max_retries=retries))

BASE_DIR = Path(__file__).resolve().parent / "cirr-dataset"
CAP_DIR = BASE_DIR / "captions"
SPLIT_DIR = BASE_DIR / "image_splits"
IMG_DIR = BASE_DIR / "images"
CAP_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    ("captions/cap.rc2.train.json", CAP_DIR / "cap.rc2.train.json"),
    ("captions/cap.rc2.val.json", CAP_DIR / "cap.rc2.val.json"),
    ("captions/cap.rc2.test1.json", CAP_DIR / "cap.rc2.test1.json"),
    ("image_splits/split.rc2.train.json", SPLIT_DIR / "split.rc2.train.json"),
    ("image_splits/split.rc2.val.json", SPLIT_DIR / "split.rc2.val.json"),
    ("image_splits/split.rc2.test1.json", SPLIT_DIR / "split.rc2.test1.json"),
]

for rel_path, dst in FILES:
    if dst.exists() and dst.stat().st_size > 1000:
        print(f"[SKIP] {dst.name} ({dst.stat().st_size:,} bytes)")
        continue
    ok = False
    for branch in ("cirr_dataset", "main", "master"):
        url = f"https://raw.githubusercontent.com/Cuberick-Orion/CIRR/{branch}/{rel_path}"
        r = session.get(url, timeout=60)
        if r.status_code == 200 and len(r.content) > 100:
            dst.write_bytes(r.content)
            print(f"[OK] {dst.name} <- {branch} ({len(r.content):,} bytes)")
            ok = True
            break
    if not ok:
        raise RuntimeError(f"Failed to download {rel_path}")

dev_zip = IMG_DIR / "dev_img.zip"
dev_dir = IMG_DIR / "dev"
if not (dev_dir.exists() and any(dev_dir.rglob("*.png"))):
    urls = [
        "https://lil.nlp.cornell.edu/nlvr/exs/dev_img.zip",
        "https://huggingface.co/datasets/nlvr/nlvr2/resolve/main/dev_img.zip",
    ]
    downloaded = False
    for url in urls:
        try:
            print(f"Downloading dev_img.zip from {url} ...")
            with session.get(url, stream=True, timeout=120) as r:
                if r.status_code == 200:
                    with open(dev_zip, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                    print(f"[OK] dev_img.zip ({dev_zip.stat().st_size:,} bytes)")
                    downloaded = True
                    break
                else:
                    print(f"[WARN] HTTP {r.status_code} from {url}")
        except Exception as e:
            print(f"[WARN] Error from {url}: {e}")
    if not downloaded:
        raise RuntimeError("Failed to download dev_img.zip from all sources")
    print("Extracting dev_img.zip ...")
    with zipfile.ZipFile(dev_zip, "r") as zf:
        zf.extractall(IMG_DIR)
    print("[OK] Extracted dev_img.zip")

pngs = list(IMG_DIR.rglob("*.png"))
print(f"Total PNGs under {IMG_DIR}: {len(pngs)}")
