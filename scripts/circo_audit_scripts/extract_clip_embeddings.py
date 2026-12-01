import json
import os
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(ROOT_DIR, "circo-dataset")
AUDIT_PATH = os.path.join(BASE_DIR, "downloaded_images_audit.json")
IMG_DIR = os.path.join(BASE_DIR, "COCO2017_unlabeled", "unlabeled2017")
MODEL_PATH = os.path.join(BASE_DIR, "models", "clip_vit_b32_vision.onnx")
OUT_NPZ = os.path.join(BASE_DIR, "circo_clip_vitb32_val_embeddings.npz")

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(1, 3, 1, 1)


def preprocess_image(path: str, size: int = 224) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w < h:
            new_w = size
            new_h = int(round(h * (size / w)))
        else:
            new_h = size
            new_w = int(round(w * (size / h)))
        im = im.resize((new_w, new_h), Image.Resampling.BICUBIC)
        left = (new_w - size) // 2
        top = (new_h - size) // 2
        im = im.crop((left, top, left + size, top + size))
        arr = np.asarray(im, dtype=np.float32) / 255.0  # HWC
        arr = np.transpose(arr, (2, 0, 1))[None, ...]  # 1x3x224x224
        arr = (arr - MEAN) / STD
        return arr


def main():
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        audit = json.load(f)

    records = [r for r in audit["records"] if r["status"] == "ok"]
    print(f"Loaded {len(records)} verified images.")

    sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    print(f"ONNX input={in_name}, output={out_name}")

    batch_size = 32
    img_ids = []
    roles = []
    embs = []

    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        xs = [preprocess_image(os.path.join(IMG_DIR, r["file_name"])) for r in batch]
        x = np.concatenate(xs, axis=0).astype(np.float32)
        out = sess.run([out_name], {in_name: x})[0]
        if out.ndim > 2:
            out = out.reshape(out.shape[0], -1)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        out = out / np.clip(norms, 1e-12, None)
        embs.append(out.astype(np.float32))
        img_ids.extend([r["id"] for r in batch])
        roles.extend([r["role"] for r in batch])
        if (start // batch_size) % 10 == 0 or start + batch_size >= len(records):
            print(f"Embedded {min(start + batch_size, len(records))}/{len(records)}")

    emb_mat = np.concatenate(embs, axis=0)
    img_ids_arr = np.array(img_ids, dtype=np.int64)
    roles_arr = np.array(roles)

    np.savez_compressed(OUT_NPZ, img_ids=img_ids_arr, roles=roles_arr, embeddings=emb_mat)
    print(f"Saved {OUT_NPZ}: shape={emb_mat.shape}, mean_norm={np.linalg.norm(emb_mat, axis=1).mean():.6f}")


if __name__ == "__main__":
    main()
