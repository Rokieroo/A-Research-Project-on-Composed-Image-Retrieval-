import csv
import json
import os
import re
from collections import Counter, defaultdict
import numpy as np
from scipy import stats

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(ROOT_DIR, "circo-dataset")
VAL_PATH = os.path.join(BASE_DIR, "annotations", "val.json")
TEST_PATH = os.path.join(BASE_DIR, "annotations", "test.json")
COCO_INFO_PATH = os.path.join(BASE_DIR, "COCO2017_unlabeled", "annotations", "image_info_unlabeled2017.json")
AUDIT_PATH = os.path.join(BASE_DIR, "downloaded_images_audit.json")
EMB_PATH = os.path.join(BASE_DIR, "circo_clip_vitb32_val_embeddings.npz")

OUT_DIR = ROOT_DIR
STATS_OUT = os.path.join(OUT_DIR, "circo_dataset_stats.json")
CSV_OUT = os.path.join(OUT_DIR, "circo_queries_classified.csv")
ANOM_OUT = os.path.join(OUT_DIR, "circo_hygiene_anomalies.json")

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "and", "or", "is", "are", "was", "were", "be", "been", "being", "has", "have",
    "had", "that", "this", "these", "those", "it", "its", "as", "into", "over",
    "under", "near", "next", "front", "back", "up", "down", "out", "off", "two",
    "three", "four", "some", "several", "many", "one", "other", "another", "same",
    "different", "photo", "image", "picture", "shows", "showing", "there", "where",
    "who", "which", "while", "but", "not", "no", "wearing", "holding", "sitting",
    "standing", "looking", "placed", "set", "taken", "shot", "background", "foreground"
}

SUPERCATEGORIES = {
    "person": ["person", "people", "man", "woman", "boy", "girl", "child", "children", "kid", "kids", "baby", "player", "skier", "surfer", "rider", "crowd", "couple", "family", "lady", "gentleman", "pedestrian", "soldier", "worker", "chef", "police"],
    "animal": ["dog", "cat", "bird", "horse", "cow", "sheep", "elephant", "bear", "zebra", "giraffe", "duck", "goose", "pigeon", "seagull", "squirrel", "monkey", "animal", "pet", "puppy", "kitten", "flock", "herd", "deer", "goat", "pig", "chicken", "owl", "eagle", "swan"],
    "sports": ["surfboard", "skateboard", "ski", "skis", "snowboard", "tennis", "baseball", "soccer", "football", "basketball", "frisbee", "kite", "ball", "bat", "racket", "surf", "skate", "wave", "court", "field", "pitch", "helmet", "glove"],
    "vehicle": ["car", "truck", "bus", "train", "airplane", "plane", "boat", "ship", "bicycle", "bike", "motorcycle", "motorbike", "scooter", "van", "taxi", "cab", "helicopter", "jet", "tram", "trolley", "carriage", "cart", "vehicle", "traffic"],
    "food": ["pizza", "cake", "sandwich", "burger", "hot dog", "donut", "doughnut", "apple", "banana", "orange", "fruit", "vegetable", "salad", "pasta", "bread", "soup", "food", "meal", "dish", "snack", "dessert", "ice cream", "coffee", "tea", "wine", "beer", "drink", "breakfast", "dinner", "lunch", "broccoli", "carrot", "cookie", "pie"],
    "accessory": ["umbrella", "hat", "cap", "glasses", "sunglasses", "bag", "backpack", "handbag", "purse", "suitcase", "luggage", "tie", "scarf", "watch", "shoe", "shoes", "boot", "boots", "coat", "jacket", "dress", "shirt", "suit", "outfit", "clothes", "clothing", "watch", "belt"],
    "electronic": ["laptop", "computer", "phone", "cellphone", "smartphone", "tv", "television", "monitor", "screen", "keyboard", "mouse", "camera", "remote", "tablet", "headphones", "speaker", "microwave", "oven", "electronic"],
    "kitchen": ["cup", "mug", "glass", "bottle", "bowl", "plate", "fork", "knife", "spoon", "pot", "pan", "kettle", "teapot", "pitcher", "vase", "jar", "tray", "tableware"],
    "furniture": ["chair", "couch", "sofa", "bed", "table", "desk", "bench", "stool", "cabinet", "shelf", "bookshelf", "dresser", "armchair", "furniture", "cushion", "pillow"],
    "indoor": ["room", "kitchen", "bathroom", "bedroom", "living room", "office", "classroom", "restaurant", "cafe", "shop", "store", "library", "museum", "church", "hall", "mirror", "clock", "lamp", "window", "door", "curtain", "rug", "carpet", "wall", "floor", "toilet", "sink", "bathtub", "shower", "book", "teddy bear"],
    "outdoor": ["street", "road", "highway", "bridge", "building", "house", "tower", "castle", "church", "park", "garden", "forest", "tree", "trees", "mountain", "hill", "beach", "ocean", "sea", "lake", "river", "pond", "water", "sky", "snow", "grass", "field", "city", "town", "sign", "stop sign", "traffic light", "fire hydrant", "bench", "sunset", "sunrise", "night", "outdoor"],
    "appliance": ["refrigerator", "fridge", "oven", "stove", "microwave", "toaster", "blender", "washer", "washing machine", "dryer", "dishwasher", "fan", "heater", "air conditioner"],
}

# Order matters slightly for tie-breaking; we score all matches and pick highest hit count
GROUP_META = {
    "G1": "Attribute / Color / Material / State",
    "G2": "Action / Pose / Viewpoint / Cardinality",
    "G3": "Background / Context / Location / Spatial",
    "G4": "Addition (Add Accompanying Element)",
    "G5": "Negation / Removal",
    "G6": "Subject / Entity / Breed / Type Swap",
}

PAT_G6 = re.compile(
    r"\b(instead of|rather than|different breed|different kind|different type|different species|"
    r"different animal|different vehicle|different food|different object|replaced by|replaced with|"
    r"swap|another kind|another type|another breed)\b"
)
PAT_G5 = re.compile(
    r"\b(no|without|not|missing|removed|remove|none|doesn't|isn't|aren't|don't|lack|lacks|"
    r"lacking|only one|alone|by itself|by himself|by herself|no longer|empty of)\b"
)
PAT_G4 = re.compile(
    r"\b(also|add|added|adding|additional|extra|accompanied|together with|plus|in addition|"
    r"there (is|are) (a|an|some|more|multiple|several|two|three|four|people|person)|"
    r"(holding|wearing|carrying|with) (a|an|some) (?!(different|same|more|less|new|old|other)\b)[a-z]+|"
    r"(has|have|shows|show|contains|includes) (a|an|some|more|multiple|several) "
    r"(?!(different|same|higher|lower|better|worse|larger|smaller|bigger|darker|brighter|lighter|"
    r"color|colour|colors|style|shape|size|quality|angle|view|viewpoint|background|foreground|"
    r"resolution|contrast|lighting|exposure|pattern|design|material|texture)\b)[a-z]+)\b"
)
PAT_G3 = re.compile(
    r"\b(background|foreground|indoor|indoors|outdoor|outdoors|outside|inside|street|road|"
    r"beach|snow|snowy|grass|water|ocean|sea|lake|river|sky|clouds|night|daytime|sunny|rain|"
    r"rainy|park|forest|woods|room|kitchen|bathroom|bedroom|table|wall|mountain|mountains|city|"
    r"urban|field|floor|ground|behind|in front of|next to|beside|under|underneath|above|"
    r"on top of|surrounded by|environment|setting|location|track|air|tree|trees|garden|bridge|"
    r"building|buildings|window|desk|shelf|sand|dirt|mud|ice|winter|summer|autumn|spring)\b"
)
PAT_G2 = re.compile(
    r"\b(standing|sitting|seated|lying|laying|running|jumping|leaping|flying|playing|eating|"
    r"drinking|sleeping|looking|facing|riding|walking|swimming|smiling|crying|talking|"
    r"holding|carrying|wearing|catching|throwing|kicking|climbing|reading|writing|"
    r"angle|view|viewpoint|close-up|closeup|closer|zoomed|far|farther|further|distance|"
    r"top|side|front|back|rear|aerial|overhead|portrait|profile|taken from|shot from|"
    r"two|three|four|five|six|seven|eight|nine|ten|several|multiple|many|few|fewer|couple|pair|"
    r"group|crowd|both|half|less people|more people)\b"
)
PAT_G1 = re.compile(
    r"\b(color|colour|colors|colours|colorful|colourful|red|blue|green|yellow|black|white|"
    r"brown|orange|pink|purple|grey|gray|silver|gold|golden|blonde|dark|darker|bright|brighter|"
    r"light|lighter|grayscale|black and white|monochrome|sepia|b&w|"
    r"big|bigger|large|larger|small|smaller|tiny|huge|tall|taller|short|shorter|long|longer|wide|wider|"
    r"old|older|new|newer|modern|vintage|antique|wooden|metal|metallic|glass|plastic|leather|fabric|"
    r"striped|spotted|plaid|checkered|floral|patterned|open|closed|empty|full|clean|dirty|wet|dry|"
    r"quality|blurry|sharp|clear|resolution|style|shape|round|square|tall|thin|thick|bare|crowded)\b"
)


def classify_query(shared_concept: str, relative_caption: str):
    rc = relative_caption.lower().strip()
    tags = []
    if PAT_G6.search(rc):
        tags.append("G6")
    if PAT_G5.search(rc):
        tags.append("G5")
    if PAT_G4.search(rc):
        tags.append("G4")
    if PAT_G3.search(rc):
        tags.append("G3")
    if PAT_G2.search(rc):
        tags.append("G2")
    if PAT_G1.search(rc):
        tags.append("G1")

    # Primary mutually-exclusive group with priority
    if "G6" in tags:
        primary = "G6"
    elif "G5" in tags:
        primary = "G5"
    elif "G4" in tags:
        primary = "G4"
    elif "G3" in tags:
        primary = "G3"
    elif "G2" in tags:
        primary = "G2"
    elif "G1" in tags:
        primary = "G1"
    else:
        primary = "G1"  # fallback for general comparative/appearance edits
        tags.append("G1_fallback")

    return primary, tags


def map_supercategory(shared_concept: str) -> str:
    sc = shared_concept.lower()
    scores = {}
    for cat, kws in SUPERCATEGORIES.items():
        s = 0
        for kw in kws:
            if re.search(rf"\b{re.escape(kw)}\b", sc):
                s += 1
        if s > 0:
            scores[cat] = s
    if not scores:
        return "other"
    # Prefer animal/person/vehicle/food/sports/appliance/electronic/furniture/kitchen/accessory/indoor/outdoor
    priority = ["person", "animal", "vehicle", "food", "sports", "electronic", "appliance", "furniture", "kitchen", "accessory", "indoor", "outdoor"]
    best_score = max(scores.values())
    for p in priority:
        if scores.get(p, 0) == best_score:
            return p
    return max(scores, key=scores.get)


def content_words(text: str):
    words = re.findall(r"[a-z]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def linguistic_features(rc: str):
    rc_l = rc.lower().strip()
    words = re.findall(r"\b[\w'-]+\b", rc_l)
    starts_vp = bool(re.match(r"^(is|are|has|have|shows|show|contains|features|wears|wearing|looks|seems|was|were)\b", rc_l))
    has_conj = bool(re.search(r"\b(and|while|but)\b|,", rc_l))
    has_neg = bool(PAT_G5.search(rc_l))
    has_card = bool(re.search(r"\b(two|three|four|five|six|seven|eight|nine|ten|several|multiple|many|few|fewer|couple|pair|only one|single)\b", rc_l))
    has_comp = bool(re.search(r"\b(more|less|fewer|bigger|larger|smaller|taller|shorter|longer|wider|darker|brighter|lighter|older|newer|closer|farther|further|different|same|higher|lower|better)\b", rc_l))
    has_view = bool(re.search(r"\b(angle|view|viewpoint|close-up|closeup|zoomed|distance|top|side|front|back|aerial|overhead|taken from|shot from)\b", rc_l))
    has_spatial = bool(PAT_G3.search(rc_l))
    return {
        "word_count": len(words),
        "char_count": len(rc),
        "starts_vp": starts_vp,
        "has_conj": has_conj,
        "has_neg": has_neg,
        "has_card": has_card,
        "has_comp": has_comp,
        "has_view": has_view,
        "has_spatial": has_spatial,
    }


def main():
    with open(VAL_PATH, "r", encoding="utf-8") as f:
        val_data = json.load(f)
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    with open(COCO_INFO_PATH, "r", encoding="utf-8") as f:
        coco_info = json.load(f)
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        img_audit = json.load(f)

    emb_npz = np.load(EMB_PATH)
    emb_ids = emb_npz["img_ids"]
    emb_roles = emb_npz["roles"]
    emb_mat = emb_npz["embeddings"]
    id_to_idx = {int(iid): idx for idx, iid in enumerate(emb_ids)}

    # Embedding sanity check
    dist_idxs = [idx for idx, r in enumerate(emb_roles) if str(r) == "distractor_sample"]
    dist_mat = emb_mat[dist_idxs]
    dist_sub = dist_mat[:100]
    sim_sub = dist_sub @ dist_sub.T
    self_sim = float(np.diag(sim_sub).mean())
    rand_pair_sim = float(sim_sub[~np.eye(100, dtype=bool)].mean())

    coco_id_to_meta = {img["id"]: img for img in coco_info["images"]}

    # Process queries
    rows = []
    val_gt_counts = []
    val_cohesions = []
    val_ref_tgt_sims = []
    val_ref_ext_sims = []
    val_tgt_ext_sims = []
    val_ref_gt_mean_sims = []
    val_ref_gt_max_sims = []
    val_ref_dist_mean_sims = []
    val_ref_dist_max_sims = []

    anomalies = {
        "ref_in_gt": [],
        "target_not_in_gt": [],
        "target_not_first_gt": [],
        "dup_in_gt": [],
        "dup_captions_val": [],
        "dup_captions_test": [],
        "dup_captions_cross_split": [],
        "dup_ref_caption_pairs": [],
        "cross_split_ref_overlap": [],
        "shared_concept_leakage_val": [],
        "shared_concept_leakage_test": [],
        "missing_in_coco_info": [],
        "near_duplicate_ref_target_gt92": [],
        "near_duplicate_ref_any_gt_gt92": [],
        "grayscale_images": [r for r in img_audit["records"] if r.get("mode") == "L"],
    }

    for split_name, data in [("val", val_data), ("test", test_data)]:
        for q in data:
            qid = q["id"]
            ref_id = q["reference_img_id"]
            rc = q["relative_caption"]
            sc = q["shared_concept"]
            sa = q.get("semantic_aspects", [])
            primary_g, tags = classify_query(sc, rc)
            supercat = map_supercategory(sc)
            lf = linguistic_features(rc)
            sc_cw = content_words(sc)
            rc_cw = content_words(rc)
            overlap_cw = sorted(sc_cw & rc_cw)
            has_leakage = len(overlap_cw) > 0

            if has_leakage:
                key = "shared_concept_leakage_val" if split_name == "val" else "shared_concept_leakage_test"
                anomalies[key].append({"id": qid, "shared_concept": sc, "relative_caption": rc, "overlap": overlap_cw})

            if ref_id not in coco_id_to_meta:
                anomalies["missing_in_coco_info"].append({"split": split_name, "id": qid, "img_id": ref_id, "role": "ref"})

            row = {
                "split": split_name,
                "id": qid,
                "reference_img_id": ref_id,
                "target_img_id": q.get("target_img_id", ""),
                "num_gt": len(q["gt_img_ids"]) if "gt_img_ids" in q else "",
                "shared_concept": sc,
                "relative_caption": rc,
                "supercategory": supercat,
                "primary_group": primary_g,
                "tags": "|".join(tags),
                "word_count": lf["word_count"],
                "char_count": lf["char_count"],
                "starts_vp": lf["starts_vp"],
                "has_conj": lf["has_conj"],
                "has_neg": lf["has_neg"],
                "has_card": lf["has_card"],
                "has_comp": lf["has_comp"],
                "has_view": lf["has_view"],
                "has_spatial": lf["has_spatial"],
                "sc_leakage": has_leakage,
                "sc_leakage_words": "|".join(overlap_cw),
                "semantic_aspects": "|".join(sa),
                "gt_cohesion": "",
                "cos_ref_target": "",
                "cos_ref_gt_mean": "",
                "cos_ref_gt_max": "",
                "cos_ref_ext_mean": "",
                "cos_target_ext_mean": "",
                "cos_ref_dist_mean": "",
                "cos_ref_dist_max": "",
            }

            if split_name == "val":
                tgt_id = q["target_img_id"]
                gt_ids = q["gt_img_ids"]
                val_gt_counts.append(len(gt_ids))

                if ref_id in gt_ids:
                    anomalies["ref_in_gt"].append({"id": qid, "ref": ref_id, "rc": rc})
                if tgt_id not in gt_ids:
                    anomalies["target_not_in_gt"].append({"id": qid, "tgt": tgt_id, "gt": gt_ids})
                elif gt_ids[0] != tgt_id:
                    anomalies["target_not_first_gt"].append({"id": qid, "tgt": tgt_id, "gt0": gt_ids[0]})
                if len(gt_ids) != len(set(gt_ids)):
                    anomalies["dup_in_gt"].append({"id": qid, "gt": gt_ids})

                for gid in gt_ids:
                    if gid not in coco_id_to_meta:
                        anomalies["missing_in_coco_info"].append({"split": "val", "id": qid, "img_id": gid, "role": "gt"})

                e_ref = emb_mat[id_to_idx[ref_id]]
                e_tgt = emb_mat[id_to_idx[tgt_id]]
                e_gts = np.stack([emb_mat[id_to_idx[g]] for g in gt_ids], axis=0)

                cos_ref_tgt = float(e_ref @ e_tgt)
                cos_ref_gts = e_gts @ e_ref
                cos_ref_gt_mean = float(cos_ref_gts.mean())
                cos_ref_gt_max = float(cos_ref_gts.max())

                cos_ref_dist = dist_mat @ e_ref
                cos_ref_dist_mean = float(cos_ref_dist.mean())
                cos_ref_dist_max = float(cos_ref_dist.max())

                row["cos_ref_target"] = round(cos_ref_tgt, 6)
                row["cos_ref_gt_mean"] = round(cos_ref_gt_mean, 6)
                row["cos_ref_gt_max"] = round(cos_ref_gt_max, 6)
                row["cos_ref_dist_mean"] = round(cos_ref_dist_mean, 6)
                row["cos_ref_dist_max"] = round(cos_ref_dist_max, 6)

                val_ref_tgt_sims.append(cos_ref_tgt)
                val_ref_gt_mean_sims.append(cos_ref_gt_mean)
                val_ref_gt_max_sims.append(cos_ref_gt_max)
                val_ref_dist_mean_sims.append(cos_ref_dist_mean)
                val_ref_dist_max_sims.append(cos_ref_dist_max)

                if cos_ref_tgt > 0.92:
                    anomalies["near_duplicate_ref_target_gt92"].append({"id": qid, "cos": round(cos_ref_tgt, 4), "ref": ref_id, "tgt": tgt_id, "rc": rc})
                if cos_ref_gt_max > 0.92:
                    anomalies["near_duplicate_ref_any_gt_gt92"].append({"id": qid, "cos_max": round(cos_ref_gt_max, 4), "ref": ref_id, "rc": rc})

                if len(gt_ids) >= 2:
                    gt_sim_mat = e_gts @ e_gts.T
                    n_g = len(gt_ids)
                    cohesion = float((gt_sim_mat.sum() - n_g) / (n_g * (n_g - 1)))
                    row["gt_cohesion"] = round(cohesion, 6)
                    val_cohesions.append((qid, len(gt_ids), cohesion))

                ext_ids = [g for g in gt_ids if g != tgt_id]
                if ext_ids:
                    e_ext = np.stack([emb_mat[id_to_idx[g]] for g in ext_ids], axis=0)
                    c_ref_ext = float((e_ext @ e_ref).mean())
                    c_tgt_ext = float((e_ext @ e_tgt).mean())
                    row["cos_ref_ext_mean"] = round(c_ref_ext, 6)
                    row["cos_target_ext_mean"] = round(c_tgt_ext, 6)
                    val_ref_ext_sims.append((qid, cos_ref_tgt, c_ref_ext, c_tgt_ext))

            rows.append(row)

    # Save CSV
    fieldnames = list(rows[0].keys())
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Duplicate caption checks
    val_rc_counter = Counter(q["relative_caption"].strip().lower() for q in val_data)
    test_rc_counter = Counter(q["relative_caption"].strip().lower() for q in test_data)
    anomalies["dup_captions_val"] = [{"rc": k, "count": v} for k, v in val_rc_counter.items() if v > 1]
    anomalies["dup_captions_test"] = [{"rc": k, "count": v} for k, v in test_rc_counter.items() if v > 1]
    cross_rc = sorted(set(val_rc_counter.keys()) & set(test_rc_counter.keys()))
    anomalies["dup_captions_cross_split"] = cross_rc

    ref_rc_counter = Counter((q["reference_img_id"], q["relative_caption"].strip().lower()) for q in val_data + test_data)
    anomalies["dup_ref_caption_pairs"] = [{"ref": k[0], "rc": k[1], "count": v} for k, v in ref_rc_counter.items() if v > 1]

    val_refs = {q["reference_img_id"] for q in val_data}
    test_refs = {q["reference_img_id"] for q in test_data}
    anomalies["cross_split_ref_overlap"] = sorted(val_refs & test_refs)

    # Corpus 123k breakdown
    all_coco_ids = set(coco_id_to_meta.keys())
    val_gts_all = set()
    val_targets_all = set()
    for q in val_data:
        val_targets_all.add(q["target_img_id"])
        val_gts_all.update(q["gt_img_ids"])

    used_any = val_refs | test_refs | val_gts_all
    pure_distractors = all_coco_ids - used_any
    val_ref_only = val_refs - (test_refs | val_gts_all)
    test_ref_only = test_refs - (val_refs | val_gts_all)
    val_gt_only = val_gts_all - (val_refs | test_refs)
    dual_val_ref_and_gt = val_refs & val_gts_all
    dual_test_ref_and_val_gt = test_refs & val_gts_all
    dual_val_ref_and_test_ref = val_refs & test_refs

    # Corpus metadata stats
    widths = np.array([img["width"] for img in coco_info["images"]])
    heights = np.array([img["height"] for img in coco_info["images"]])
    ars = widths / np.clip(heights, 1, None)
    licenses = Counter(img.get("license", -1) for img in coco_info["images"])

    # Statistical tests val vs test
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]
    all_rows = rows

    g_labels = [f"G{i}" for i in range(1, 7)]
    val_g_counts = [sum(1 for r in val_rows if r["primary_group"] == g) for g in g_labels]
    test_g_counts = [sum(1 for r in test_rows if r["primary_group"] == g) for g in g_labels]
    chi2_g, p_g, _, _ = stats.chi2_contingency([val_g_counts, test_g_counts])

    val_wc = [r["word_count"] for r in val_rows]
    test_wc = [r["word_count"] for r in test_rows]
    u_wc, p_wc = stats.mannwhitneyu(val_wc, test_wc, alternative="two-sided")

    # GT cohesion vs num_gt correlation
    if val_cohesions:
        rho_gt_coh, p_gt_coh = stats.spearmanr([x[1] for x in val_cohesions], [x[2] for x in val_cohesions])
    else:
        rho_gt_coh, p_gt_coh = 0.0, 1.0

    # Target vs Extended GT Wilcoxon test
    if val_ref_ext_sims:
        stat_w, p_w = stats.wilcoxon([x[1] for x in val_ref_ext_sims], [x[2] for x in val_ref_ext_sims])
    else:
        stat_w, p_w = 0.0, 1.0

    # Group-level aggregations
    group_stats = {}
    for g in g_labels:
        vr = [r for r in val_rows if r["primary_group"] == g]
        tr = [r for r in test_rows if r["primary_group"] == g]
        ar = vr + tr
        cohs = [r["gt_cohesion"] for r in vr if r["gt_cohesion"] != ""]
        rt = [r["cos_ref_target"] for r in vr]
        rgm = [r["cos_ref_gt_mean"] for r in vr]
        rgx = [r["cos_ref_gt_max"] for r in vr]
        rdm = [r["cos_ref_dist_mean"] for r in vr]
        rdx = [r["cos_ref_dist_max"] for r in vr]
        rext = [r["cos_ref_ext_mean"] for r in vr if r["cos_ref_ext_mean"] != ""]
        text = [r["cos_target_ext_mean"] for r in vr if r["cos_target_ext_mean"] != ""]
        group_stats[g] = {
            "name": GROUP_META[g],
            "val_count": len(vr),
            "val_pct": round(100 * len(vr) / len(val_rows), 2),
            "test_count": len(tr),
            "test_pct": round(100 * len(tr) / len(test_rows), 2),
            "total_count": len(ar),
            "total_pct": round(100 * len(ar) / len(all_rows), 2),
            "val_avg_gt": round(float(np.mean([r["num_gt"] for r in vr])), 3) if vr else 0,
            "val_median_gt": float(np.median([r["num_gt"] for r in vr])) if vr else 0,
            "avg_word_count_all": round(float(np.mean([r["word_count"] for r in ar])), 2),
            "val_gt_cohesion_mean": round(float(np.mean(cohs)), 4) if cohs else None,
            "val_cos_ref_target_mean": round(float(np.mean(rt)), 4) if rt else None,
            "val_cos_ref_gt_mean": round(float(np.mean(rgm)), 4) if rgm else None,
            "val_cos_ref_gt_max_mean": round(float(np.mean(rgx)), 4) if rgx else None,
            "val_cos_ref_ext_mean": round(float(np.mean(rext)), 4) if rext else None,
            "val_cos_target_ext_mean": round(float(np.mean(text)), 4) if text else None,
            "val_cos_ref_dist_mean": round(float(np.mean(rdm)), 4) if rdm else None,
            "val_cos_ref_dist_max_mean": round(float(np.mean(rdx)), 4) if rdx else None,
            "example_val": {"id": vr[0]["id"], "sc": vr[0]["shared_concept"], "rc": vr[0]["relative_caption"], "num_gt": vr[0]["num_gt"]} if vr else None,
        }

    # Supercategory breakdown
    supercat_counts_val = Counter(r["supercategory"] for r in val_rows)
    supercat_counts_test = Counter(r["supercategory"] for r in test_rows)
    supercat_counts_all = Counter(r["supercategory"] for r in all_rows)

    # Official semantic_aspects on val
    sa_counts = Counter()
    for q in val_data:
        for a in q.get("semantic_aspects", []):
            sa_counts[a] += 1

    # GT distribution histogram on val
    gt_hist = Counter(val_gt_counts)

    # Shared concept stats
    val_scs = Counter(q["shared_concept"].strip().lower() for q in val_data)
    test_scs = Counter(q["shared_concept"].strip().lower() for q in test_data)
    all_scs = Counter(q["shared_concept"].strip().lower() for q in val_data + test_data)

    stats_summary = {
        "overview": {
            "val_queries": len(val_data),
            "test_queries": len(test_data),
            "total_queries": len(val_data) + len(test_data),
            "coco_corpus_images": len(coco_info["images"]),
            "val_total_gt_instances": int(sum(val_gt_counts)),
            "val_unique_gt_images": len(val_gts_all),
            "val_gt_mean": round(float(np.mean(val_gt_counts)), 4),
            "val_gt_std": round(float(np.std(val_gt_counts, ddof=1)), 4),
            "val_gt_min": int(np.min(val_gt_counts)),
            "val_gt_q1": float(np.percentile(val_gt_counts, 25)),
            "val_gt_median": float(np.median(val_gt_counts)),
            "val_gt_q3": float(np.percentile(val_gt_counts, 75)),
            "val_gt_p90": float(np.percentile(val_gt_counts, 90)),
            "val_gt_max": int(np.max(val_gt_counts)),
            "val_gt_mode": int(Counter(val_gt_counts).most_common(1)[0][0]),
            "val_gt_hist": {str(k): int(v) for k, v in sorted(gt_hist.items())},
            "val_unique_ref": len(val_refs),
            "test_unique_ref": len(test_refs),
            "total_unique_ref": len(val_refs | test_refs),
            "val_test_ref_overlap": len(val_refs & test_refs),
            "val_unique_shared_concept": len(val_scs),
            "test_unique_shared_concept": len(test_scs),
            "total_unique_shared_concept": len(all_scs),
            "val_test_shared_concept_overlap": len(set(val_scs.keys()) & set(test_scs.keys())),
            "top_shared_concepts": all_scs.most_common(15),
        },
        "embedding_sanity": {
            "model": "Qdrant/clip-ViT-B-32-vision (ONNX, 512-D L2-normalized)",
            "num_embedded": int(emb_mat.shape[0]),
            "self_similarity_mean": round(self_sim, 6),
            "random_distractor_pair_cos_mean": round(rand_pair_sim, 4),
            "val_ref_target_cos_mean": round(float(np.mean(val_ref_tgt_sims)), 4),
        },
        "taxonomy": {
            "group_stats": group_stats,
            "val_vs_test_chi2": round(float(chi2_g), 4),
            "val_vs_test_chi2_p": round(float(p_g), 4),
            "multi_label_tag_counts_all": {g: sum(1 for r in all_rows if g in r["tags"].split("|")) for g in g_labels},
            "supercategory_val": dict(supercat_counts_val),
            "supercategory_test": dict(supercat_counts_test),
            "supercategory_all": dict(supercat_counts_all),
        },
        "multi_gt_anatomy": {
            "num_queries_with_ge2_gt": len(val_cohesions),
            "num_queries_single_gt": sum(1 for c in val_gt_counts if c == 1),
            "gt_cohesion_mean": round(float(np.mean([x[2] for x in val_cohesions])), 4),
            "gt_cohesion_median": round(float(np.median([x[2] for x in val_cohesions])), 4),
            "spearman_num_gt_vs_cohesion_rho": round(float(rho_gt_coh), 4),
            "spearman_num_gt_vs_cohesion_p": round(float(p_gt_coh), 4),
            "cos_ref_target_ge2_mean": round(float(np.mean([x[1] for x in val_ref_ext_sims])), 4),
            "cos_ref_ext_gt_mean": round(float(np.mean([x[2] for x in val_ref_ext_sims])), 4),
            "cos_target_ext_gt_mean": round(float(np.mean([x[3] for x in val_ref_ext_sims])), 4),
            "wilcoxon_ref_target_vs_ref_ext_stat": round(float(stat_w), 2),
            "wilcoxon_ref_target_vs_ref_ext_p": float(p_w),
        },
        "linguistic": {
            "val_word_mean": round(float(np.mean(val_wc)), 2),
            "val_word_median": float(np.median(val_wc)),
            "test_word_mean": round(float(np.mean(test_wc)), 2),
            "test_word_median": float(np.median(test_wc)),
            "all_word_mean": round(float(np.mean(val_wc + test_wc)), 2),
            "all_word_std": round(float(np.std(val_wc + test_wc, ddof=1)), 2),
            "all_word_min": int(np.min(val_wc + test_wc)),
            "all_word_max": int(np.max(val_wc + test_wc)),
            "val_vs_test_wc_mannwhitney_p": round(float(p_wc), 4),
            "starts_vp_pct_all": round(100 * sum(1 for r in all_rows if r["starts_vp"]) / len(all_rows), 2),
            "has_conj_pct_all": round(100 * sum(1 for r in all_rows if r["has_conj"]) / len(all_rows), 2),
            "has_neg_pct_all": round(100 * sum(1 for r in all_rows if r["has_neg"]) / len(all_rows), 2),
            "has_card_pct_all": round(100 * sum(1 for r in all_rows if r["has_card"]) / len(all_rows), 2),
            "has_comp_pct_all": round(100 * sum(1 for r in all_rows if r["has_comp"]) / len(all_rows), 2),
            "has_view_pct_all": round(100 * sum(1 for r in all_rows if r["has_view"]) / len(all_rows), 2),
            "has_spatial_pct_all": round(100 * sum(1 for r in all_rows if r["has_spatial"]) / len(all_rows), 2),
            "sc_leakage_val_count": len(anomalies["shared_concept_leakage_val"]),
            "sc_leakage_val_pct": round(100 * len(anomalies["shared_concept_leakage_val"]) / len(val_data), 2),
            "sc_leakage_test_count": len(anomalies["shared_concept_leakage_test"]),
            "sc_leakage_test_pct": round(100 * len(anomalies["shared_concept_leakage_test"]) / len(test_data), 2),
            "official_val_semantic_aspects": {k: {"count": v, "pct": round(100 * v / len(val_data), 2)} for k, v in sorted(sa_counts.items())},
        },
        "visual_geometry": {
            "cos_ref_target_mean": round(float(np.mean(val_ref_tgt_sims)), 4),
            "cos_ref_target_median": round(float(np.median(val_ref_tgt_sims)), 4),
            "cos_ref_gt_mean": round(float(np.mean(val_ref_gt_mean_sims)), 4),
            "cos_ref_gt_max_mean": round(float(np.mean(val_ref_gt_max_sims)), 4),
            "cos_ref_dist_mean": round(float(np.mean(val_ref_dist_mean_sims)), 4),
            "cos_ref_dist_max_mean": round(float(np.mean(val_ref_dist_max_sims)), 4),
            "ref_target_gt_085": sum(1 for x in val_ref_tgt_sims if x > 0.85),
            "ref_target_gt_090": sum(1 for x in val_ref_tgt_sims if x > 0.90),
            "ref_target_gt_092": sum(1 for x in val_ref_tgt_sims if x > 0.92),
            "ref_any_gt_gt_085": sum(1 for x in val_ref_gt_max_sims if x > 0.85),
            "ref_any_gt_gt_090": sum(1 for x in val_ref_gt_max_sims if x > 0.90),
            "ref_any_gt_gt_092": sum(1 for x in val_ref_gt_max_sims if x > 0.92),
            "ref_max_gt_exceeds_ref_max_dist_pct": round(100 * sum(1 for g, d in zip(val_ref_gt_max_sims, val_ref_dist_max_sims) if g > d) / len(val_data), 2),
        },
        "corpus_123k_and_hygiene": {
            "total_coco_images": len(all_coco_ids),
            "pure_distractors": len(pure_distractors),
            "pure_distractors_pct": round(100 * len(pure_distractors) / len(all_coco_ids), 2),
            "used_in_circo_total": len(used_any),
            "val_ref_only": len(val_ref_only),
            "test_ref_only": len(test_ref_only),
            "val_gt_only": len(val_gt_only),
            "dual_val_ref_and_val_gt": len(dual_val_ref_and_gt),
            "dual_test_ref_and_val_gt": len(dual_test_ref_and_val_gt),
            "dual_val_ref_and_test_ref": len(dual_val_ref_and_test_ref),
            "coco_width_mean": round(float(widths.mean()), 1),
            "coco_height_mean": round(float(heights.mean()), 1),
            "coco_aspect_ratio_median": round(float(np.median(ars)), 3),
            "coco_licenses": {str(k): int(v) for k, v in sorted(licenses.items())},
            "hygiene_counts": {
                "ref_in_gt": len(anomalies["ref_in_gt"]),
                "target_not_in_gt": len(anomalies["target_not_in_gt"]),
                "target_not_first_gt": len(anomalies["target_not_first_gt"]),
                "dup_in_gt": len(anomalies["dup_in_gt"]),
                "dup_captions_val": len(anomalies["dup_captions_val"]),
                "dup_captions_test": len(anomalies["dup_captions_test"]),
                "dup_captions_cross_split": len(anomalies["dup_captions_cross_split"]),
                "dup_ref_caption_pairs": len(anomalies["dup_ref_caption_pairs"]),
                "cross_split_ref_overlap": len(anomalies["cross_split_ref_overlap"]),
                "sc_leakage_total": len(anomalies["shared_concept_leakage_val"]) + len(anomalies["shared_concept_leakage_test"]),
                "missing_in_coco_info": len(anomalies["missing_in_coco_info"]),
                "near_dup_ref_target_gt92": len(anomalies["near_duplicate_ref_target_gt92"]),
                "near_dup_ref_any_gt_gt92": len(anomalies["near_duplicate_ref_any_gt_gt92"]),
                "downloaded_errors": img_audit["error_count"],
                "downloaded_dim_mismatch": img_audit["dim_mismatch_count"],
                "downloaded_grayscale_L": len(anomalies["grayscale_images"]),
            },
        },
    }

    with open(STATS_OUT, "w", encoding="utf-8") as f:
        json.dump(stats_summary, f, indent=2, ensure_ascii=False)
    with open(ANOM_OUT, "w", encoding="utf-8") as f:
        json.dump(anomalies, f, indent=2, ensure_ascii=False)

    print("Saved stats to:", STATS_OUT)
    print("Overview:", json.dumps(stats_summary["overview"], indent=2))
    print("Embedding sanity:", json.dumps(stats_summary["embedding_sanity"], indent=2))
    print("Taxonomy G1-G6:")
    for g in g_labels:
        gs = group_stats[g]
        print(f"  {g} ({gs['name']}): val={gs['val_count']} ({gs['val_pct']}%), test={gs['test_count']} ({gs['test_pct']}%), avg_gt={gs['val_avg_gt']}, coh={gs['val_gt_cohesion_mean']}, cos_rt={gs['val_cos_ref_target_mean']}")
    print("Hygiene counts:", json.dumps(stats_summary["corpus_123k_and_hygiene"]["hygiene_counts"], indent=2))


if __name__ == "__main__":
    main()
