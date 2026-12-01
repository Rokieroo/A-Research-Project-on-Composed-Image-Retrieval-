import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import requests
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(ROOT_DIR, "circo-dataset")
VAL_PATH = os.path.join(BASE_DIR, "annotations", "val.json")
TEST_PATH = os.path.join(BASE_DIR, "annotations", "test.json")
COCO_INFO_PATH = os.path.join(BASE_DIR, "COCO2017_unlabeled", "annotations", "image_info_unlabeled2017.json")
IMG_DIR = os.path.join(BASE_DIR, "COCO2017_unlabeled", "unlabeled2017")
AUDIT_PATH = os.path.join(BASE_DIR, "downloaded_images_audit.json")

os.makedirs(IMG_DIR, exist_ok=True)

with open(VAL_PATH, "r", encoding="utf-8") as f:
    val_data = json.load(f)
with open(TEST_PATH, "r", encoding="utf-8") as f:
    test_data = json.load(f)
with open(COCO_INFO_PATH, "r", encoding="utf-8") as f:
    coco_info = json.load(f)

id_to_meta = {img["id"]: img for img in coco_info["images"]}

val_ids = set()
for q in val_data:
    val_ids.add(q["reference_img_id"])
    val_ids.add(q["target_img_id"])
    val_ids.update(q["gt_img_ids"])

test_ref_ids = {q["reference_img_id"] for q in test_data}
used_ids = val_ids | test_ref_ids

all_ids = sorted(id_to_meta.keys())
pure_distractor_pool = [iid for iid in all_ids if iid not in used_ids]
rng = random.Random(42)
distractor_sample = rng.sample(pure_distractor_pool, 500)

target_download_ids = sorted(val_ids | set(distractor_sample))
print(f"Unique val IDs: {len(val_ids)}, Distractor sample: {len(distractor_sample)}, Total to download: {len(target_download_ids)}")


def download_and_verify(img_id: int):
    meta = id_to_meta.get(img_id)
    if meta is None:
        return {"id": img_id, "status": "missing_in_coco_info"}
    fname = meta["file_name"]
    out_path = os.path.join(IMG_DIR, fname)
    url = meta.get("coco_url") or f"http://images.cocodataset.org/unlabeled2017/{fname}"

    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            with open(out_path, "wb") as f:
                f.write(resp.content)
        except Exception as e:
            return {"id": img_id, "file_name": fname, "status": "download_error", "error": str(e)}

    try:
        with Image.open(out_path) as im:
            im.verify()
        with Image.open(out_path) as im2:
            w, h = im2.size
            mode = im2.mode
        fsize = os.path.getsize(out_path)
        dim_match = (w == meta["width"] and h == meta["height"])
        return {
            "id": img_id,
            "file_name": fname,
            "status": "ok",
            "width": w,
            "height": h,
            "meta_width": meta["width"],
            "meta_height": meta["height"],
            "dim_match": dim_match,
            "mode": mode,
            "file_size": fsize,
            "role": "val" if img_id in val_ids else "distractor_sample",
        }
    except Exception as e:
        return {"id": img_id, "file_name": fname, "status": "corrupt_image", "error": str(e)}


results = []
with ThreadPoolExecutor(max_workers=16) as ex:
    futs = [ex.submit(download_and_verify, iid) for iid in target_download_ids]
    for idx, fut in enumerate(as_completed(futs), 1):
        results.append(fut.result())
        if idx % 300 == 0 or idx == len(target_download_ids):
            print(f"Processed {idx}/{len(target_download_ids)}")

ok_count = sum(1 for r in results if r["status"] == "ok")
err_count = len(results) - ok_count
dim_mismatch = sum(1 for r in results if r["status"] == "ok" and not r["dim_match"])
modes = {}
for r in results:
    if r["status"] == "ok":
        modes[r["mode"]] = modes.get(r["mode"], 0) + 1

summary = {
    "total_requested": len(target_download_ids),
    "val_unique_ids": len(val_ids),
    "distractor_sample_ids": len(distractor_sample),
    "ok_count": ok_count,
    "error_count": err_count,
    "dim_mismatch_count": dim_mismatch,
    "modes": modes,
    "distractor_sample_list": distractor_sample,
    "errors": [r for r in results if r["status"] != "ok"],
    "records": results,
}
with open(AUDIT_PATH, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(f"Done! OK={ok_count}, Errors={err_count}, DimMismatch={dim_mismatch}, Modes={modes}")
