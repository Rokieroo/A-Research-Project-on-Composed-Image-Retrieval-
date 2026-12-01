import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
CIRR_DIR = BASE_DIR / "cirr-dataset"
CAP_DIR = CIRR_DIR / "captions"
SPLIT_DIR = CIRR_DIR / "image_splits"
DEV_IMG_DIR = CIRR_DIR / "images" / "dev"
EMB_CACHE = CIRR_DIR / "val_vitb32_embeddings.npz"

OUT_JSON = BASE_DIR / "cirr_dataset_stats.json"
OUT_CSV = BASE_DIR / "cirr_queries_classified.csv"

GROUP_LABELS = {
    "G1": "G1: Thuộc tính & Ngoại hình cùng đối tượng",
    "G2": "G2: Số lượng & Phép đếm",
    "G3": "G3: Phủ định & Loại bỏ chi tiết",
    "G4": "G4: Thêm đối tượng & Chi tiết mới",
    "G5": "G5: Tư thế, Hành động & Góc nhìn",
    "G6": "G6: Bối cảnh, Nền & Bố cục không gian",
    "G7": "G7: Chuyển đổi đối tượng / Mô tả mở",
}

# Regex patterns (word-boundary, case-insensitive)
RE_G3_NEG = re.compile(
    r"\b(no|not|without|remove|removing|removed|less|fewer|exclude|excluding|missing|lack|lacking|empty|none|nothing|neither|take away|taken away|clear of|rid of)\b",
    re.I,
)
RE_G2_COUNT = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|1|2|3|4|5|6|7|8|9|10|single|only one|pair|couple|duo|trio|group|crowd|several|multiple|many|more|fewer|alone|solo|both|half|double)\b",
    re.I,
)
RE_G4_ADD = re.compile(
    r"\b(add|added|adding|another|extra|plus|also|along with|next to|beside|holding|carrying|wearing|has a|has an|have a|with a|with an|include|including|surrounded by)\b",
    re.I,
)
RE_G1_ATTR = re.compile(
    r"\b(red|blue|green|yellow|black|white|brown|gray|grey|orange|pink|purple|gold|golden|silver|blonde|dark|darker|light|lighter|bright|brighter|color|colored|colour|coloured|striped|spotted|plaid|patterned|solid|wooden|metal|metallic|plastic|glass|leather|fuzzy|fluffy|furry|bigger|larger|smaller|taller|shorter|longer|wider|thinner|older|younger|style|type|kind|breed)\b",
    re.I,
)
RE_G5_POSE = re.compile(
    r"\b(sit|sitting|sat|stand|standing|stood|lie|lying|lay|laid|run|running|walk|walking|jump|jumping|fly|flying|swim|swimming|eat|eating|drink|drinking|sleep|sleeping|look|looking|face|facing|turn|turned|turning|smile|smiling|open|opened|closed|close-up|close up|closeup|zoom|zoomed|portrait|side view|profile|front|back|upside down|playing|holding)\b",
    re.I,
)
RE_G6_BG = re.compile(
    r"\b(background|foreground|indoor|indoors|outdoor|outdoors|inside|outside|grass|lawn|field|snow|ice|water|ocean|sea|beach|sand|river|lake|pool|sky|cloud|clouds|night|daylight|sun|sunny|rain|forest|woods|tree|trees|mountain|street|road|room|kitchen|table|floor|ground|wall|couch|sofa|bed|chair|cage|fence|park|city|building|house)\b",
    re.I,
)

# Reference-dependent markers (for Text-only solvability vs Reference-dependent)
RE_REF_DEP = re.compile(
    r"\b(same|instead|more|fewer|less|remove|removing|removed|change|changed|changing|different|another|other|keep|keeping|kept|still|now|replace|replacing|replaced|add|added|adding|make|made|turn|turned|darker|lighter|brighter|bigger|larger|smaller|taller|shorter|longer|closer|further|farther|it|its|this|that|these|those|them|they|their|only|no|not|without|rather than|as well|too|also|instead of)\b",
    re.I,
)

# 10 Attribute Dimensions
ATTR_PATTERNS = {
    "Màu sắc": re.compile(r"\b(red|blue|green|yellow|black|white|brown|gray|grey|orange|pink|purple|gold|golden|silver|blonde|dark|darker|light|lighter|bright|brighter|color|colored|colour)\b", re.I),
    "Số lượng / Đếm": RE_G2_COUNT,
    "Vị trí / Không gian": re.compile(r"\b(left|right|top|bottom|center|middle|front|back|behind|above|below|under|on|in|next to|beside|between|near|far|corner|side|foreground|background)\b", re.I),
    "Hành động / Tư thế": re.compile(r"\b(sit|sitting|stand|standing|lie|lying|run|running|walk|walking|jump|jumping|fly|flying|swim|swimming|eat|eating|drink|drinking|sleep|sleeping|look|looking|facing|smiling|playing|holding|carrying)\b", re.I),
    "Bối cảnh / Nền": RE_G6_BG,
    "Loài vật / Đối tượng": re.compile(r"\b(dog|dogs|cat|cats|bird|birds|horse|horses|cow|cows|sheep|bear|bears|elephant|giraffe|zebra|monkey|lion|tiger|fish|duck|ducks|animal|animals|person|people|man|men|woman|women|child|children|boy|girl|car|cars|boat|plane|train|bike|bicycle|flower|flowers|food|bottle|cup|glass|book|chair|table)\b", re.I),
    "Phủ định / Loại bỏ": RE_G3_NEG,
    "Góc chụp / Cận cảnh": re.compile(r"\b(close-up|close up|closeup|zoom|zoomed|far|distant|wide|angle|view|side|profile|aerial|overhead|cropped|full body|portrait)\b", re.I),
    "Kích thước / Tỷ lệ": re.compile(r"\b(big|bigger|large|larger|huge|giant|small|smaller|tiny|little|tall|taller|short|shorter|long|longer|wide|wider|thin|thinner|thick|fat)\b", re.I),
    "Ánh sáng / Thời tiết": re.compile(r"\b(sun|sunny|bright|dark|night|day|daylight|shadow|shadows|light|lighting|rain|rainy|snow|snowy|cloudy|fog|foggy|sunset|sunrise|lit)\b", re.I),
}


def classify_query(caption: str) -> str:
    """Priority-ordered, mutually exclusive qualitative visual transformation classifier."""
    c = caption.strip()
    if RE_G3_NEG.search(c):
        return "G3"
    if RE_G2_COUNT.search(c):
        return "G2"
    if RE_G4_ADD.search(c):
        return "G4"
    if RE_G1_ATTR.search(c):
        return "G1"
    if RE_G5_POSE.search(c):
        return "G5"
    if RE_G6_BG.search(c):
        return "G6"
    return "G7"


def is_ref_dependent(caption: str) -> bool:
    return bool(RE_REF_DEP.search(caption))


def extract_attr_flags(caption: str) -> dict:
    return {k: bool(pat.search(caption)) for k, pat in ATTR_PATTERNS.items()}


def parse_nlvr_id(img_id: str):
    # Format: dev-244-0-img0 or train-11041-2-img0 or test1-147-1-img1
    parts = img_id.split("-")
    if len(parts) >= 4:
        return parts[0], f"{parts[0]}-{parts[1]}", f"{parts[0]}-{parts[1]}-{parts[2]}"
    return parts[0], img_id, img_id


def two_prop_ztest(k1: int, n1: int, k2: int, n2: int):
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p1 - p2) / se
    p_val = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(z), float(p_val)


def compute_val_embeddings(split_val: dict):
    """Extract or load cached OpenCLIP ViT-B-32 embeddings for all val images."""
    img_ids = sorted(split_val.keys())
    if EMB_CACHE.exists():
        data = np.load(EMB_CACHE, allow_pickle=False)
        cached_ids = list(data["ids"])
        if cached_ids == img_ids:
            print(f"[EMB] Loaded cached ViT-B-32 embeddings: {data['embs'].shape}")
            return dict(zip(cached_ids, data["embs"])), str(data["model_name"])

    import torch
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "ViT-B-32"
    pretrained = "laion2b_s34b_b79k"
    print(f"[EMB] Computing {model_name} ({pretrained}) on {device} for {len(img_ids)} val images...")
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
    model.eval()

    embs_list = []
    batch_size = 64
    with torch.no_grad():
        for i in range(0, len(img_ids), batch_size):
            batch_ids = img_ids[i : i + batch_size]
            imgs = []
            for iid in batch_ids:
                p = DEV_IMG_DIR / f"{iid}.png"
                im = Image.open(p).convert("RGB")
                imgs.append(preprocess(im))
            x = torch.stack(imgs).to(device)
            feat = model.encode_image(x)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            embs_list.append(feat.cpu().numpy().astype(np.float32))
    embs = np.vstack(embs_list)
    full_name = f"OpenCLIP {model_name} ({pretrained})"
    np.savez_compressed(EMB_CACHE, ids=np.array(img_ids), embs=embs, model_name=full_name)
    print(f"[EMB] Saved {embs.shape} to {EMB_CACHE}")
    return dict(zip(img_ids, embs)), full_name


def main():
    splits = ["train", "val", "test1"]
    caps = {}
    img_splits = {}
    for sp in splits:
        caps[sp] = json.load(open(CAP_DIR / f"cap.rc2.{sp}.json", encoding="utf-8"))
        img_splits[sp] = json.load(open(SPLIT_DIR / f"split.rc2.{sp}.json", encoding="utf-8"))

    # 1. Verify val images on disk
    val_img_ok = 0
    val_img_missing = []
    val_img_corrupt = []
    for iid in img_splits["val"]:
        p = DEV_IMG_DIR / f"{iid}.png"
        if not p.exists():
            val_img_missing.append(iid)
        else:
            try:
                with Image.open(p) as im:
                    im.verify()
                val_img_ok += 1
            except Exception:
                val_img_corrupt.append(iid)

    # 2. Classify all queries and build unified DataFrame
    rows = []
    for sp in splits:
        for item in caps[sp]:
            cap = item["caption"]
            grp = classify_query(cap)
            ref_dep = is_ref_dependent(cap)
            words = cap.strip().split()
            attrs = extract_attr_flags(cap)
            t_hard = item.get("target_hard", None)
            t_soft = item.get("target_soft", {})
            members = item["img_set"]["members"]
            soft_pos_other = [
                k for k, v in t_soft.items()
                if v >= 0.5 and k != t_hard and k != item["reference"]
            ]
            soft_neg = [k for k, v in t_soft.items() if v < 0]
            distractors = [m for m in members if m != item["reference"] and m != t_hard]
            dist_soft_pos = [d for d in distractors if t_soft.get(d, 0) >= 0.5]

            row = {
                "split": sp,
                "pairid": item["pairid"],
                "reference": item["reference"],
                "target_hard": t_hard if t_hard is not None else "",
                "caption": cap,
                "group": grp,
                "ref_dependent": ref_dep,
                "word_count": len(words),
                "char_count": len(cap.strip()),
                "img_set_id": item["img_set"]["id"],
                "img_set_size": len(members),
                "has_target_soft": len(t_soft) > 0,
                "soft_count_total": len(t_soft),
                "soft_pos_other_count": len(soft_pos_other),
                "soft_neg_count": len(soft_neg),
                "distractor_soft_pos_count": len(dist_soft_pos),
            }
            for ak, av in attrs.items():
                row[f"attr_{ak}"] = av
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"[CSV] Saved {len(df)} rows to {OUT_CSV}")

    # 3. Compute Split Overview & Paper Reconciliation
    split_overview = {}
    soft_weight_dist = {}
    for sp in splits:
        sub = caps[sp]
        sp_imgs = set(img_splits[sp].keys())
        refs = [x["reference"] for x in sub]
        thards = [x["target_hard"] for x in sub if "target_hard" in x]
        img_sets = [x["img_set"]["id"] for x in sub]
        set_sizes = Counter(len(x["img_set"]["members"]) for x in sub)

        w_counter = Counter()
        has_soft = 0
        soft_pos_other_q = 0
        soft_neg_q = 0
        soft_1_other = 0
        soft_05_other = 0
        for x in sub:
            ts = x.get("target_soft", {})
            if ts:
                has_soft += 1
            th = x.get("target_hard")
            ref = x["reference"]
            has_pos_o = False
            has_neg = False
            for k, v in ts.items():
                w_counter[str(v)] += 1
                if k != th and k != ref:
                    if v >= 0.5:
                        has_pos_o = True
                    if v == 1.0:
                        soft_1_other += 1
                    elif v == 0.5:
                        soft_05_other += 1
                if v < 0:
                    has_neg = True
            if has_pos_o:
                soft_pos_other_q += 1
            if has_neg:
                soft_neg_q += 1

        split_overview[sp] = {
            "num_queries": len(sub),
            "pct_of_total": round(len(sub) / len(df) * 100, 2),
            "num_split_images": len(sp_imgs),
            "unique_references": len(set(refs)),
            "unique_targets": len(set(thards)) if thards else None,
            "unique_img_sets": len(set(img_sets)),
            "img_set_sizes": {str(k): v for k, v in set_sizes.items()},
            "queries_with_target_soft": has_soft if sp != "test1" else None,
            "pct_with_target_soft": round(has_soft / len(sub) * 100, 2) if sp != "test1" else None,
            "queries_with_extra_soft_pos": soft_pos_other_q if sp != "test1" else None,
            "queries_with_soft_neg": soft_neg_q if sp != "test1" else None,
            "extra_soft_1_0_labels": soft_1_other if sp != "test1" else None,
            "extra_soft_0_5_labels": soft_05_other if sp != "test1" else None,
            "word_count_mean": round(float(df[df["split"] == sp]["word_count"].mean()), 2),
            "word_count_median": float(df[df["split"] == sp]["word_count"].median()),
            "word_count_p95": float(np.percentile(df[df["split"] == sp]["word_count"], 95)),
            "word_count_min": int(df[df["split"] == sp]["word_count"].min()),
            "word_count_max": int(df[df["split"] == sp]["word_count"].max()),
        }
        soft_weight_dist[sp] = dict(w_counter)

    # 4. Qualitative Taxonomy G1-G7
    taxonomy_summary = {}
    for g in sorted(GROUP_LABELS.keys()):
        gdf = df[df["group"] == g]
        per_sp = {}
        for sp in splits:
            sg = gdf[gdf["split"] == sp]
            sp_total = len(df[df["split"] == sp])
            per_sp[sp] = {
                "count": int(len(sg)),
                "pct": round(len(sg) / sp_total * 100, 2),
            }
        # Representative example from val
        val_g = gdf[gdf["split"] == "val"]
        ex_row = val_g.iloc[0] if len(val_g) > 0 else gdf.iloc[0]
        taxonomy_summary[g] = {
            "label": GROUP_LABELS[g],
            "count_all": int(len(gdf)),
            "pct_all": round(len(gdf) / len(df) * 100, 2),
            "per_split": per_sp,
            "word_count_mean": round(float(gdf["word_count"].mean()), 2),
            "word_count_median": float(gdf["word_count"].median()),
            "ref_dependent_pct": round(float(gdf["ref_dependent"].mean() * 100), 2),
            "text_only_solvable_pct": round(float((~gdf["ref_dependent"]).mean() * 100), 2),
            "example_pairid": int(ex_row["pairid"]),
            "example_caption": str(ex_row["caption"]),
        }

    # 5. img_set Structural Analysis
    img_set_stats = {}
    for sp in splits:
        sub = caps[sp]
        ref_in = sum(1 for x in sub if x["reference"] in x["img_set"]["members"])
        th_in = sum(1 for x in sub if x.get("target_hard") in x["img_set"]["members"]) if sp != "test1" else None
        soft_in = sum(
            1 for x in sub if set(x.get("target_soft", {}).keys()).issubset(set(x["img_set"]["members"]))
        ) if sp != "test1" else None

        # NLVR2 set_id diversity per unique img_set
        unique_sets = {}
        fanout = Counter()
        img_to_sets = defaultdict(set)
        for x in sub:
            sid = x["img_set"]["id"]
            fanout[sid] += 1
            if sid not in unique_sets:
                unique_sets[sid] = x["img_set"]["members"]
            for m in x["img_set"]["members"]:
                img_to_sets[m].add(sid)

        nlvr_set_counts = Counter()
        for sid, mems in unique_sets.items():
            nlvr_sets = {parse_nlvr_id(m)[1] for m in mems}
            nlvr_set_counts[len(nlvr_sets)] += 1

        fan_vals = list(fanout.values())
        multi_set_imgs = sum(1 for m, sids in img_to_sets.items() if len(sids) >= 2)
        fn_in_subset = sum(
            1 for x in sub
            if any(
                x.get("target_soft", {}).get(m, 0) >= 0.5
                for m in x["img_set"]["members"]
                if m != x["reference"] and m != x.get("target_hard")
            )
        ) if sp != "test1" else None

        img_set_stats[sp] = {
            "unique_img_sets": len(unique_sets),
            "ref_in_members_count": ref_in,
            "ref_in_members_pct": round(ref_in / len(sub) * 100, 2),
            "target_hard_in_members_count": th_in,
            "target_hard_in_members_pct": round(th_in / len(sub) * 100, 2) if th_in is not None else None,
            "target_soft_subset_of_members_count": soft_in,
            "fanout_min": int(min(fan_vals)),
            "fanout_median": float(np.median(fan_vals)),
            "fanout_mean": round(float(np.mean(fan_vals)), 2),
            "fanout_max": int(max(fan_vals)),
            "fanout_distribution": {str(k): v for k, v in sorted(Counter(fan_vals).items())},
            "nlvr_distinct_sets_per_img_set": {str(k): v for k, v in sorted(nlvr_set_counts.items())},
            "images_in_multiple_img_sets": multi_set_imgs,
            "images_in_multiple_img_sets_pct": round(multi_set_imgs / len(img_to_sets) * 100, 2),
            "queries_with_soft_pos_distractor": fn_in_subset,
            "queries_with_soft_pos_distractor_pct": round(fn_in_subset / len(sub) * 100, 2) if fn_in_subset is not None else None,
            "random_subset_r1_pct": 20.0,
            "random_global_r1_pct": round(100.0 / (len(img_splits[sp]) - 1), 4),
        }

    # 6. Linguistic & 10 Attribute Dimensions
    attr_cols = [f"attr_{k}" for k in ATTR_PATTERNS.keys()]
    attr_overall = {
        k: {
            "count": int(df[f"attr_{k}"].sum()),
            "pct": round(float(df[f"attr_{k}"].mean() * 100), 2),
        }
        for k in ATTR_PATTERNS.keys()
    }
    attr_matrix = {}
    for g in sorted(GROUP_LABELS.keys()):
        gdf = df[df["group"] == g]
        attr_matrix[g] = {
            k: round(float(gdf[f"attr_{k}"].mean() * 100), 2)
            for k in ATTR_PATTERNS.keys()
        }

    linguistic_stats = {
        "overall_ref_dependent_count": int(df["ref_dependent"].sum()),
        "overall_ref_dependent_pct": round(float(df["ref_dependent"].mean() * 100), 2),
        "overall_text_only_solvable_count": int((~df["ref_dependent"]).sum()),
        "overall_text_only_solvable_pct": round(float((~df["ref_dependent"]).mean() * 100), 2),
        "per_split_ref_dependent_pct": {
            sp: round(float(df[df["split"] == sp]["ref_dependent"].mean() * 100), 2)
            for sp in splits
        },
        "attr_overall": attr_overall,
        "attr_by_group_pct": attr_matrix,
    }

    # 7. Visual Embedding Geometry on val (2,297 images)
    val_embs, emb_model_name = compute_val_embeddings(img_splits["val"])
    geom_rows = []
    soft_pos_sims = []
    soft_neg_sims = []
    intra_set_sims = []
    seen_sets = set()

    for item in caps["val"]:
        ref = item["reference"]
        th = item["target_hard"]
        mems = item["img_set"]["members"]
        sid = item["img_set"]["id"]
        e_ref = val_embs[ref]
        e_th = val_embs[th]
        sim_ref_th = float(np.dot(e_ref, e_th))

        dists = [m for m in mems if m != ref and m != th]
        d_sims = [float(np.dot(e_ref, val_embs[d])) for d in dists]
        mean_d = float(np.mean(d_sims))
        max_d = float(np.max(d_sims))
        delta_vis = sim_ref_th - mean_d

        for k, v in item.get("target_soft", {}).items():
            if k != ref and k != th and k in val_embs:
                s = float(np.dot(e_ref, val_embs[k]))
                if v >= 0.5:
                    soft_pos_sims.append(s)
                elif v < 0:
                    soft_neg_sims.append(s)

        if sid not in seen_sets:
            seen_sets.add(sid)
            mat = np.stack([val_embs[m] for m in mems])
            pmat = mat @ mat.T
            triu = pmat[np.triu_indices(len(mems), k=1)]
            intra_set_sims.extend(triu.tolist())

        geom_rows.append({
            "pairid": item["pairid"],
            "group": classify_query(item["caption"]),
            "sim_ref_th": sim_ref_th,
            "sim_ref_dist_mean": mean_d,
            "sim_ref_dist_max": max_d,
            "delta_vis": delta_vis,
            "inverted_mean": delta_vis < 0,
            "inverted_max": max_d > sim_ref_th,
        })

    gdf_vis = pd.DataFrame(geom_rows)
    # Random baseline pairwise cosine across val corpus
    rng = np.random.default_rng(42)
    val_ids_arr = list(val_embs.keys())
    idx1 = rng.integers(0, len(val_ids_arr), size=10000)
    idx2 = rng.integers(0, len(val_ids_arr), size=10000)
    rand_sims = [
        float(np.dot(val_embs[val_ids_arr[i]], val_embs[val_ids_arr[j]]))
        for i, j in zip(idx1, idx2) if i != j
    ]

    vis_by_group = {}
    for g in sorted(GROUP_LABELS.keys()):
        subg = gdf_vis[gdf_vis["group"] == g]
        vis_by_group[g] = {
            "count": int(len(subg)),
            "sim_ref_th_mean": round(float(subg["sim_ref_th"].mean()), 4),
            "sim_ref_dist_mean": round(float(subg["sim_ref_dist_mean"].mean()), 4),
            "sim_ref_dist_max_mean": round(float(subg["sim_ref_dist_max"].mean()), 4),
            "delta_vis_mean": round(float(subg["delta_vis"].mean()), 4),
            "inverted_mean_pct": round(float(subg["inverted_mean"].mean() * 100), 2),
            "inverted_max_pct": round(float(subg["inverted_max"].mean() * 100), 2),
        }

    visual_geometry = {
        "encoder": emb_model_name,
        "val_queries_measured": len(gdf_vis),
        "sim_ref_th_mean": round(float(gdf_vis["sim_ref_th"].mean()), 4),
        "sim_ref_dist_mean": round(float(gdf_vis["sim_ref_dist_mean"].mean()), 4),
        "sim_ref_dist_max_mean": round(float(gdf_vis["sim_ref_dist_max"].mean()), 4),
        "delta_vis_mean": round(float(gdf_vis["delta_vis"].mean()), 4),
        "inverted_mean_count": int(gdf_vis["inverted_mean"].sum()),
        "inverted_mean_pct": round(float(gdf_vis["inverted_mean"].mean() * 100), 2),
        "inverted_max_count": int(gdf_vis["inverted_max"].sum()),
        "inverted_max_pct": round(float(gdf_vis["inverted_max"].mean() * 100), 2),
        "soft_pos_sim_mean": round(float(np.mean(soft_pos_sims)), 4) if soft_pos_sims else None,
        "soft_neg_sim_mean": round(float(np.mean(soft_neg_sims)), 4) if soft_neg_sims else None,
        "intra_img_set_pairwise_sim_mean": round(float(np.mean(intra_set_sims)), 4),
        "random_corpus_pairwise_sim_mean": round(float(np.mean(rand_sims)), 4),
        "by_group": vis_by_group,
    }

    # 8. Corpus Anatomy & Hygiene Audit
    corpus_anatomy = {}
    hygiene_audit = {
        "val_images_ok": val_img_ok,
        "val_images_missing": len(val_img_missing),
        "val_images_corrupt": len(val_img_corrupt),
    }

    split_img_sets = {sp: set(img_splits[sp].keys()) for sp in splits}
    hygiene_audit["cross_split_image_overlap"] = {
        "train_val": len(split_img_sets["train"] & split_img_sets["val"]),
        "train_test1": len(split_img_sets["train"] & split_img_sets["test1"]),
        "val_test1": len(split_img_sets["val"] & split_img_sets["test1"]),
    }

    for sp in splits:
        sub = caps[sp]
        all_imgs = split_img_sets[sp]
        refs = {x["reference"] for x in sub}
        thards = {x["target_hard"] for x in sub if "target_hard" in x}
        mems_all = {m for x in sub for m in x["img_set"]["members"]}
        pure_dist = mems_all - refs - thards
        unused = all_imgs - mems_all - refs - thards
        dual_role = refs & thards

        corpus_anatomy[sp] = {
            "total_images": len(all_imgs),
            "unique_ref": len(refs),
            "unique_target_hard": len(thards) if sp != "test1" else None,
            "dual_role_ref_and_target": len(dual_role) if sp != "test1" else None,
            "pure_img_set_distractor_only": len(pure_dist),
            "unused_orphan_images": len(unused),
        }

        # Hygiene checks
        ref_eq_th = sum(1 for x in sub if x.get("target_hard") == x["reference"]) if sp != "test1" else None
        pairs = [(x["reference"], x["target_hard"]) for x in sub if "target_hard" in x]
        pair_counts = Counter(pairs)
        dup_pairs = sum(v - 1 for v in pair_counts.values() if v > 1)
        dup_pair_groups = sum(1 for v in pair_counts.values() if v > 1)
        pair_set = set(pairs)
        reciprocal_pairs = sum(1 for a, b in pair_set if (b, a) in pair_set) // 2

        th_in_soft = sum(1 for x in sub if x.get("target_hard") in x.get("target_soft", {})) if sp != "test1" else None
        ref_in_soft = sum(1 for x in sub if x["reference"] in x.get("target_soft", {})) if sp != "test1" else None
        soft_outside_split = sum(
            1 for x in sub if any(k not in all_imgs for k in x.get("target_soft", {}))
        ) if sp != "test1" else None

        cap_counts = Counter(x["caption"].strip().lower() for x in sub)
        dup_caps = sum(v - 1 for v in cap_counts.values() if v > 1)
        short_caps = sum(1 for x in sub if len(x["caption"].strip().split()) <= 3)

        hygiene_audit[sp] = {
            "ref_eq_target_hard": ref_eq_th,
            "duplicate_directed_pairs": dup_pairs if sp != "test1" else None,
            "duplicate_pair_groups": dup_pair_groups if sp != "test1" else None,
            "reciprocal_pairs": reciprocal_pairs if sp != "test1" else None,
            "target_hard_in_target_soft": th_in_soft,
            "reference_in_target_soft": ref_in_soft,
            "target_soft_outside_split": soft_outside_split,
            "exact_duplicate_captions": dup_caps,
            "ultra_short_captions_le3_words": short_caps,
        }

    # 9. Sampling Bias: First-500 prefix of val vs Full val (4,181)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    sub500 = val_df.iloc[:500]
    g_keys = sorted(GROUP_LABELS.keys())
    c500 = [int((sub500["group"] == g).sum()) for g in g_keys]
    cfull = [int((val_df["group"] == g).sum()) for g in g_keys]
    # Chi-square against expected proportions from full val
    exp_500 = [c / len(val_df) * len(sub500) for c in cfull]
    chi2_g, p_chi2_g = stats.chisquare(f_obs=c500, f_exp=exp_500)

    sb_groups = {}
    for g in g_keys:
        k1 = int((sub500["group"] == g).sum())
        k2 = int((val_df["group"] == g).sum())
        z, pv = two_prop_ztest(k1, len(sub500), k2, len(val_df))
        sb_groups[g] = {
            "sub500_count": k1,
            "sub500_pct": round(k1 / len(sub500) * 100, 2),
            "full_val_count": k2,
            "full_val_pct": round(k2 / len(val_df) * 100, 2),
            "diff_pp": round(k1 / len(sub500) * 100 - k2 / len(val_df) * 100, 2),
            "z_stat": round(z, 3),
            "p_val": round(pv, 4),
        }

    z_ref, p_ref = two_prop_ztest(
        int(sub500["ref_dependent"].sum()), len(sub500),
        int(val_df["ref_dependent"].sum()), len(val_df)
    )
    z_soft, p_soft = two_prop_ztest(
        int(sub500["has_target_soft"].sum()), len(sub500),
        int(val_df["has_target_soft"].sum()), len(val_df)
    )

    sampling_bias = {
        "sub500_n": len(sub500),
        "full_val_n": len(val_df),
        "sub500_unique_img_sets": int(sub500["img_set_id"].nunique()),
        "full_val_unique_img_sets": int(val_df["img_set_id"].nunique()),
        "sub500_unique_refs": int(sub500["reference"].nunique()),
        "full_val_unique_refs": int(val_df["reference"].nunique()),
        "chi2_group_dist": round(float(chi2_g), 3),
        "chi2_p_val": round(float(p_chi2_g), 4),
        "groups": sb_groups,
        "ref_dependent": {
            "sub500_pct": round(float(sub500["ref_dependent"].mean() * 100), 2),
            "full_val_pct": round(float(val_df["ref_dependent"].mean() * 100), 2),
            "p_val": round(p_ref, 4),
        },
        "has_target_soft": {
            "sub500_pct": round(float(sub500["has_target_soft"].mean() * 100), 2),
            "full_val_pct": round(float(val_df["has_target_soft"].mean() * 100), 2),
            "p_val": round(p_soft, 4),
        },
    }

    # Select interesting edge-case examples for Contact Sheet (val)
    soft_fn_ex = val_df[val_df["distractor_soft_pos_count"] > 0].iloc[0]["pairid"]
    inv_ex = gdf_vis[gdf_vis["inverted_mean"]].sort_values("delta_vis").iloc[0]["pairid"]

    out = {
        "total_queries": len(df),
        "total_images_all_splits": sum(len(v) for v in img_splits.values()),
        "split_overview": split_overview,
        "soft_weight_dist": soft_weight_dist,
        "taxonomy_summary": taxonomy_summary,
        "img_set_stats": img_set_stats,
        "linguistic_stats": linguistic_stats,
        "visual_geometry": visual_geometry,
        "corpus_anatomy": corpus_anatomy,
        "hygiene_audit": hygiene_audit,
        "sampling_bias_500_vs_val": sampling_bias,
        "contact_sheet_examples": {
            **{g: taxonomy_summary[g]["example_pairid"] for g in sorted(GROUP_LABELS.keys())},
            "edge_soft_pos_distractor": int(soft_fn_ex),
            "edge_visual_inversion": int(inv_ex),
        },
    }

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[JSON] Saved full audit statistics to {OUT_JSON}")


if __name__ == "__main__":
    main()
