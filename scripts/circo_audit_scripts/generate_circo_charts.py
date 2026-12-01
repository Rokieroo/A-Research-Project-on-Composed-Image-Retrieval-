import csv
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATS_PATH = os.path.join(BASE_DIR, "circo_dataset_stats.json")
CSV_PATH = os.path.join(BASE_DIR, "circo_queries_classified.csv")
VAL_PATH = os.path.join(BASE_DIR, "circo-dataset", "annotations", "val.json")
IMG_DIR = os.path.join(BASE_DIR, "circo-dataset", "COCO2017_unlabeled", "unlabeled2017")
COCO_INFO_PATH = os.path.join(BASE_DIR, "circo-dataset", "COCO2017_unlabeled", "annotations", "image_info_unlabeled2017.json")
OUT_DIR = os.path.join(BASE_DIR, "circo_taxonomy_charts")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})

PALETTE = ["#2563eb", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"]
G_SHORT = {
    "G1": "G1: Attribute/Color",
    "G2": "G2: Action/Pose/View",
    "G3": "G3: Background/Spatial",
    "G4": "G4: Addition",
    "G5": "G5: Negation/Removal",
    "G6": "G6: Subject/Type Swap",
}

with open(STATS_PATH, "r", encoding="utf-8") as f:
    S = json.load(f)

with open(CSV_PATH, "r", encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))

with open(VAL_PATH, "r", encoding="utf-8") as f:
    VAL_RAW = {q["id"]: q for q in json.load(f)}

with open(COCO_INFO_PATH, "r", encoding="utf-8") as f:
    COCO_META = {img["id"]: img for img in json.load(f)["images"]}


def fig01():
    ov = S["overview"]
    hist = ov["val_gt_hist"]
    ks = [int(k) for k in hist.keys()]
    vs = [hist[str(k)] for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    bars = ax1.bar(ks, vs, color="#2563eb", alpha=0.88, edgecolor="#1e40af")
    for b, v in zip(bars, vs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, str(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.axvline(ov["val_gt_mean"], color="#ef4444", linestyle="--", linewidth=1.8, label=f"val mean = {ov['val_gt_mean']:.2f}")
    ax1.axvline(ov["val_gt_median"], color="#10b981", linestyle=":", linewidth=2.0, label=f"val median = {ov['val_gt_median']:.1f} (mode = {ov['val_gt_mode']})")
    ax1.axvline(4.53, color="#f59e0b", linestyle="-.", linewidth=1.6, label="Paper (1,020 avg) = 4.53")
    ax1.set_xticks(ks)
    ax1.set_xlabel("Số lượng Ground Truth / truy vấn (gt_img_ids)", fontsize=10.5)
    ax1.set_ylabel("Số lượng truy vấn (val, N = 220)", fontsize=10.5)
    ax1.set_title("A. Phân bố số lượng đáp án đúng trên tập val", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    cats = ["Tổng truy vấn", "Ref img duy nhất", "Shared concept\nduy nhất"]
    val_vals = [ov["val_queries"], ov["val_unique_ref"], ov["val_unique_shared_concept"]]
    test_vals = [ov["test_queries"], ov["test_unique_ref"], ov["test_unique_shared_concept"]]
    x = np.arange(len(cats))
    w = 0.35
    b1 = ax2.bar(x - w / 2, val_vals, w, label=f"val (N={ov['val_queries']})", color="#2563eb")
    b2 = ax2.bar(x + w / 2, test_vals, w, label=f"test (N={ov['test_queries']})", color="#0ea5e9")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 12, f"{int(h)}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=10)
    ax2.set_ylabel("Số lượng", fontsize=10.5)
    ax2.set_title("B. Quy mô & độ duy nhất giữa val và test", fontsize=11.5, fontweight="bold")
    ax2.legend(frameon=True, fontsize=9.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Tổng quan Benchmark CIRCO: Phân bố Đa đáp án & Đối chiếu val vs. test", fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, f"Nguồn: circo_dataset_stats.json | val: {ov['val_queries']} truy vấn ({ov['val_total_gt_instances']} GT), test: {ov['test_queries']} truy vấn, overlap ref: {ov['val_test_ref_overlap']}", ha="center", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "fig01_overview_and_gt_distribution.png"), dpi=300)
    plt.close()


def fig02():
    gs = S["taxonomy"]["group_stats"]
    g_keys = [f"G{i}" for i in range(1, 7)]
    labels = [G_SHORT[g] for g in g_keys]
    val_pcts = [gs[g]["val_pct"] for g in g_keys]
    test_pcts = [gs[g]["test_pct"] for g in g_keys]
    val_cnts = [gs[g]["val_count"] for g in g_keys]
    test_cnts = [gs[g]["test_count"] for g in g_keys]
    multi_cnts = [S["taxonomy"]["multi_label_tag_counts_all"][g] for g in g_keys]
    total_q = S["overview"]["total_queries"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4))
    y = np.arange(len(g_keys))
    h = 0.36
    b1 = ax1.barh(y + h / 2, val_pcts, h, label=f"val (N={S['overview']['val_queries']})", color="#2563eb")
    b2 = ax1.barh(y - h / 2, test_pcts, h, label=f"test (N={S['overview']['test_queries']})", color="#0ea5e9")
    for b, c in zip(b1, val_cnts):
        ax1.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}% ({c})", va="center", fontsize=8.5)
    for b, c in zip(b2, test_cnts):
        ax1.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}% ({c})", va="center", fontsize=8.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 40)
    ax1.set_xlabel("Tỷ lệ (%)", fontsize=10.5)
    ax1.set_title(f"A. Phân loại chính G1–G6 (val vs. test)\nχ² = {S['taxonomy']['val_vs_test_chi2']:.2f}, p = {S['taxonomy']['val_vs_test_chi2_p']:.4f}", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    multi_pcts = [100 * c / total_q for c in multi_cnts]
    bars = ax2.barh(y, multi_pcts, color=PALETTE, alpha=0.88)
    for b, c in zip(bars, multi_cnts):
        ax2.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}% ({c}/{total_q})", va="center", fontsize=9)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 62)
    ax2.set_xlabel("Tỷ lệ xuất hiện nhãn trên toàn bộ 1.020 truy vấn (%)", fontsize=10.5)
    ax2.set_title("B. Độ phủ đa nhãn (Multi-label) trên 1.020 truy vấn", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Hệ thống Phân loại Phép biến đổi Thị giác G1–G6 trên Benchmark CIRCO", fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, "Nguồn: circo_dataset_stats.json | Phân loại đối xứng dựa trên (shared_concept, relative_caption), không sử dụng semantic_aspects của riêng val", ha="center", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "fig02_taxonomy_g1_g6_distribution.png"), dpi=300)
    plt.close()


def fig03():
    sc_val = S["taxonomy"]["supercategory_val"]
    sc_test = S["taxonomy"]["supercategory_test"]
    sc_all = S["taxonomy"]["supercategory_all"]
    cats = [k for k, _ in sorted(sc_all.items(), key=lambda x: x[1], reverse=True)]
    v_pct = [100 * sc_val.get(c, 0) / S["overview"]["val_queries"] for c in cats]
    t_pct = [100 * sc_test.get(c, 0) / S["overview"]["test_queries"] for c in cats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.0, 1.25]})
    y = np.arange(len(cats))
    h = 0.38
    ax1.barh(y + h / 2, v_pct, h, label="val (%)", color="#2563eb")
    ax1.barh(y - h / 2, t_pct, h, label="test (%)", color="#0ea5e9")
    for i, c in enumerate(cats):
        ax1.text(max(v_pct[i], t_pct[i]) + 0.6, i, f"{sc_all[c]}", va="center", fontsize=8.5, color="#334155")
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 36)
    ax1.set_xlabel("Tỷ lệ (%)", fontsize=10)
    ax1.set_title("A. Phân bố 12 Siêu danh mục COCO từ shared_concept", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    g_keys = [f"G{i}" for i in range(1, 7)]
    mat = np.zeros((len(cats), len(g_keys)), dtype=int)
    cat_idx = {c: i for i, c in enumerate(cats)}
    g_idx = {g: j for j, g in enumerate(g_keys)}
    for r in ROWS:
        mat[cat_idx[r["supercategory"]], g_idx[r["primary_group"]]] += 1
    row_sums = mat.sum(axis=1, keepdims=True)
    mat_pct = 100.0 * mat / np.clip(row_sums, 1, None)

    im = ax2.imshow(mat_pct, cmap="Blues", aspect="auto", vmin=0, vmax=45)
    for i in range(len(cats)):
        for j in range(len(g_keys)):
            val_p = mat_pct[i, j]
            cnt = mat[i, j]
            txt_col = "#ffffff" if val_p > 26 else "#0f172a"
            ax2.text(j, i, f"{val_p:.0f}%\n({cnt})", ha="center", va="center", fontsize=7.8, color=txt_col)
    ax2.set_xticks(np.arange(len(g_keys)))
    ax2.set_xticklabels([f"G{i}" for i in range(1, 7)], fontsize=10, fontweight="bold")
    ax2.set_yticks(np.arange(len(cats)))
    ax2.set_yticklabels(cats, fontsize=9)
    ax2.set_title("B. Ma trận Siêu danh mục × Nhóm biến đổi G1–G6 (% theo hàng)", fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax2, fraction=0.04, pad=0.03, label="% trong siêu danh mục")

    fig.suptitle("Bản đồ Siêu danh mục COCO (shared_concept) & Tương quan với G1–G6 (N = 1.020)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, f"Nguồn: circo_queries_classified.csv | {S['overview']['total_unique_shared_concept']} shared_concept duy nhất trên 1.020 truy vấn", ha="center", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "fig03_supercategory_and_shared_concept.png"), dpi=300)
    plt.close()


def fig04():
    gs = S["taxonomy"]["group_stats"]
    mg = S["multi_gt_anatomy"]
    g_keys = [f"G{i}" for i in range(1, 7)]
    avg_gts = [gs[g]["val_avg_gt"] for g in g_keys]
    cohs = [gs[g]["val_gt_cohesion_mean"] for g in g_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    x = np.arange(len(g_keys))
    bars = ax1.bar(x, avg_gts, color=PALETTE, alpha=0.88, width=0.55)
    for b, v in zip(bars, avg_gts):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(g_keys, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Số đáp án đúng trung bình (avg_gt)", fontsize=10, color="#1e3a8a")
    ax1.set_ylim(0, 5.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax1b = ax1.twinx()
    ax1b.plot(x, cohs, color="#0f172a", marker="o", linewidth=2.2, markersize=7, label="gt_cohesion (CLIP ViT-B/32)")
    for xi, c in zip(x, cohs):
        ax1b.text(xi, c + 0.008, f"{c:.3f}", ha="center", va="bottom", fontsize=8.5, color="#0f172a", fontweight="bold")
    ax1b.set_ylabel("Độ đồng nhất nội bộ tập GT (gt_cohesion)", fontsize=10, color="#0f172a")
    ax1b.set_ylim(0.70, 0.85)
    ax1.set_title(f"A. Avg GT & Độ đồng nhất tập đáp án theo G1–G6\nSpearman ρ(|GT|, cohesion) = {mg['spearman_num_gt_vs_cohesion_rho']:.3f} (p = {mg['spearman_num_gt_vs_cohesion_p']:.3f})", fontsize=10.8, fontweight="bold")

    labels = ["cos(Ref, Target)\n[Phase 1]", "cos(Ref, Ext GT)\n[Phase 2]", "cos(Target, Ext GT)\n[Độ bám Target]"]
    vals = [mg["cos_ref_target_ge2_mean"], mg["cos_ref_ext_gt_mean"], mg["cos_target_ext_gt_mean"]]
    cols = ["#2563eb", "#0ea5e9", "#10b981"]
    b2 = ax2.bar(np.arange(3), vals, color=cols, width=0.5, alpha=0.9)
    for b, v in zip(b2, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylim(0.60, 0.82)
    ax2.set_ylabel("Mean Cosine Similarity (CLIP ViT-B/32)", fontsize=10)
    ax2.set_title(f"B. So sánh target_img_id vs. Extended GTs (N = {mg['num_queries_with_ge2_gt']} truy vấn ≥2 GT)\nWilcoxon p = {mg['wilcoxon_ref_target_vs_ref_ext_p']:.2e}", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Giải phẫu Cấu trúc Đa Đáp án (gt_img_ids) trên tập val", fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, f"Nguồn: circo_dataset_stats.json | {mg['num_queries_with_ge2_gt']} truy vấn có ≥2 GT, {mg['num_queries_single_gt']} truy vấn có đúng 1 GT", ha="center", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "fig04_multigt_anatomy_and_target_vs_ext.png"), dpi=300)
    plt.close()


def fig05():
    lg = S["linguistic"]
    val_wc = [int(r["word_count"]) for r in ROWS if r["split"] == "val"]
    test_wc = [int(r["word_count"]) for r in ROWS if r["split"] == "test"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.3))
    bins = np.arange(2, 29, 1)
    ax1.hist(val_wc, bins=bins, density=True, alpha=0.55, color="#2563eb", label=f"val (mean={lg['val_word_mean']:.2f}, med={lg['val_word_median']:.0f})")
    ax1.hist(test_wc, bins=bins, density=True, alpha=0.45, color="#0ea5e9", label=f"test (mean={lg['test_word_mean']:.2f}, med={lg['test_word_median']:.0f})")
    ax1.axvline(lg["all_word_mean"], color="#ef4444", linestyle="--", linewidth=1.8, label=f"All mean = {lg['all_word_mean']:.2f} (Paper: 10.4)")
    ax1.set_xlabel("Số từ trong relative_caption", fontsize=10)
    ax1.set_ylabel("Mật độ phân bố", fontsize=10)
    ax1.set_title(f"A. Phân bố độ dài câu lệnh (Mann-Whitney p = {lg['val_vs_test_wc_mannwhitney_p']:.4f})", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    feats = [
        ("Mở đầu cụm động từ\n(is/has/shows...)", lg["starts_vp_pct_all"]),
        ("Câu ghép liên từ\n(Conjunction)", lg["has_conj_pct_all"]),
        ("Không gian / Bối cảnh\n(Spatial/Background)", lg["has_spatial_pct_all"]),
        ("So sánh\n(Comparative)", lg["has_comp_pct_all"]),
        ("Góc nhìn\n(Viewpoint)", lg["has_view_pct_all"]),
        ("Rò rỉ shared_concept\n(test)", lg["sc_leakage_test_pct"]),
        ("Rò rỉ shared_concept\n(val)", lg["sc_leakage_val_pct"]),
        ("Phủ định\n(Negation)", lg["has_neg_pct_all"]),
        ("Số lượng\n(Cardinality)", lg["has_card_pct_all"]),
    ]
    y = np.arange(len(feats))
    vals = [f[1] for f in feats]
    cols = ["#ef4444" if "Rò rỉ" in f[0] else "#2563eb" for f in feats]
    bars = ax2.barh(y, vals, color=cols, alpha=0.88)
    for b, v in zip(bars, vals):
        ax2.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f[0] for f in feats], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Tỷ lệ (%)", fontsize=10)
    ax2.set_title("B. Đặc trưng cú pháp & Tỷ lệ rò rỉ shared_concept", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Cấu trúc Ngôn ngữ của relative_caption & Mức độ Phụ thuộc shared_concept", fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, f"Nguồn: circo_dataset_stats.json | Rò rỉ từ nội dung shared_concept vào relative_caption: {lg['sc_leakage_val_count']}/220 (val), {lg['sc_leakage_test_count']}/800 (test)", ha="center", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "fig05_linguistic_and_concept_leakage.png"), dpi=300)
    plt.close()


def fig06():
    vg = S["visual_geometry"]
    gs = S["taxonomy"]["group_stats"]
    val_rows = [r for r in ROWS if r["split"] == "val"]

    rt = [float(r["cos_ref_target"]) for r in val_rows]
    rg = [float(r["cos_ref_gt_mean"]) for r in val_rows]
    rdx = [float(r["cos_ref_dist_max"]) for r in val_rows]
    rdm = [float(r["cos_ref_dist_mean"]) for r in val_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4))
    bp = ax1.boxplot([rt, rg, rdx, rdm], tick_labels=["cos(Ref, Target)", "cos(Ref, GT mean)", "cos(Ref, Dist max\n500 mẫu)", "cos(Ref, Dist mean\n500 mẫu)"], patch_artist=True, widths=0.5)
    cols = ["#2563eb", "#0ea5e9", "#f59e0b", "#94a3b8"]
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax1.axhline(0.92, color="#ef4444", linestyle="--", linewidth=1.6, label=f"Ngưỡng lọc 0.92 (Paper) | >0.92: {vg['ref_target_gt_092']}/220")
    ax1.set_ylabel("Cosine Similarity (CLIP ViT-B/32)", fontsize=10)
    ax1.set_title("A. Phân bố độ tương đồng Ref–Target / GT / Distractor", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower left", fontsize=8.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    g_keys = [f"G{i}" for i in range(1, 7)]
    x = np.arange(len(g_keys))
    ax2.plot(x, [gs[g]["val_cos_ref_target_mean"] for g in g_keys], marker="o", linewidth=2, color="#2563eb", label="cos(Ref, Target)")
    ax2.plot(x, [gs[g]["val_cos_ref_gt_mean"] for g in g_keys], marker="s", linewidth=2, color="#0ea5e9", label="cos(Ref, GT mean)")
    ax2.plot(x, [gs[g]["val_cos_ref_dist_max_mean"] for g in g_keys], marker="^", linewidth=2, linestyle="--", color="#f59e0b", label="cos(Ref, Dist max-500)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(g_keys, fontsize=10, fontweight="bold")
    ax2.set_ylim(0.65, 0.80)
    ax2.set_ylabel("Mean Cosine Similarity", fontsize=10)
    ax2.set_title("B. Hình học Tham chiếu–Đích–Nhiễu nền theo G1–G6", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.8)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Hình học Không gian Thị giác (CLIP ViT-B/32) trên tập val (N = 220)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, f"Nguồn: circo_clip_vitb32_val_embeddings.npz | max_gt > max_dist(500): {vg['ref_max_gt_exceeds_ref_max_dist_pct']:.2f}% truy vấn", ha="center", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "fig06_visual_embedding_geometry.png"), dpi=300)
    plt.close()


def fig07():
    cp = S["corpus_123k_and_hygiene"]
    hc = cp["hygiene_counts"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))
    roles = [
        f"Pure Distractors\n({cp['pure_distractors']:,})",
        f"val GT only\n({cp['val_gt_only']})",
        f"test Ref only\n({cp['test_ref_only']})",
        f"val Ref only\n({cp['val_ref_only']})",
        f"Dual: test Ref ∩ val GT\n({cp['dual_test_ref_and_val_gt']})",
        f"Dual: val Ref ∩ val GT\n({cp['dual_val_ref_and_val_gt']})",
        f"Dual: val Ref ∩ test Ref\n({cp['dual_val_ref_and_test_ref']})",
    ]
    r_vals = [
        cp["pure_distractors"],
        cp["val_gt_only"],
        cp["test_ref_only"],
        cp["val_ref_only"],
        cp["dual_test_ref_and_val_gt"],
        cp["dual_val_ref_and_val_gt"],
        cp["dual_val_ref_and_test_ref"],
    ]
    y1 = np.arange(len(roles))
    b1 = ax1.barh(y1, r_vals, color=["#94a3b8", "#10b981", "#0ea5e9", "#2563eb", "#f59e0b", "#8b5cf6", "#ef4444"])
    ax1.set_xscale("log")
    for b, v in zip(b1, r_vals):
        ax1.text(v * 1.15, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=8.8, fontweight="bold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(roles, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0.7, 500000)
    ax1.set_xlabel("Số lượng ảnh (thang log)", fontsize=10)
    ax1.set_title(f"A. Phân rã 123.403 ảnh COCO unlabeled2017\n(98,46% là Pure Distractors)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    checks = [
        ("Rò rỉ shared_concept (val+test)", hc["sc_leakage_total"]),
        ("Trùng relative_caption (test)", hc["dup_captions_test"]),
        ("Ảnh thang xám mode='L' (val/dist)", hc["downloaded_grayscale_L"]),
        ("Trùng relative_caption (val∩test)", hc["dup_captions_cross_split"]),
        ("Trùng (ref, caption) trong test", hc["dup_ref_caption_pairs"]),
        ("Trùng ref_id giữa val & test", hc["cross_split_ref_overlap"]),
        ("ref ∈ gt_img_ids (val)", hc["ref_in_gt"]),
        ("target ∉ gt_img_ids (val)", hc["target_not_in_gt"]),
        ("Lặp phần tử trong gt_img_ids", hc["dup_in_gt"]),
        ("target > 0.92 cos(ref, target)", hc["near_dup_ref_target_gt92"]),
    ]
    y2 = np.arange(len(checks))
    c_vals = [c[1] for c in checks]
    c_cols = ["#ef4444" if v > 0 else "#10b981" for v in c_vals]
    b2 = ax2.barh(y2, c_vals, color=c_cols, alpha=0.88)
    for b, v in zip(b2, c_vals):
        ax2.text(v + 3, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=8.8, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([c[0] for c in checks], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(c_vals) * 1.18)
    ax2.set_xlabel("Số ca phát hiện", fontsize=10)
    ax2.set_title("B. Kiểm toán 10 Tiêu chí Vệ sinh Dữ liệu (Dataset Hygiene)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Giải phẫu Corpus COCO 123k & Kiểm toán Vệ sinh Dữ liệu CIRCO", fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, f"Nguồn: circo_dataset_stats.json | 0 lỗi cấu trúc GT (ref∈GT, target∉GT, dup GT), phát hiện 1 ca trùng (ref, caption) & 1 ca overlap ref val∩test", ha="center", fontsize=8.5, color="#475569")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "fig07_corpus_123k_and_hygiene_audit.png"), dpi=300)
    plt.close()


def fig08():
    import textwrap
    from PIL import ImageOps
    val_rows = [r for r in ROWS if r["split"] == "val"]
    chosen = []
    for g in [f"G{i}" for i in range(1, 7)]:
        cands = [r for r in val_rows if r["primary_group"] == g and int(r["num_gt"]) >= 3 and int(r["id"]) != 51]
        if not cands:
            cands = [r for r in val_rows if r["primary_group"] == g and int(r["id"]) != 51]
        chosen.append((g, cands[0]))
    anom = [r for r in val_rows if int(r["id"]) == 51][0]
    chosen.append(("ANOMALY", anom))

    n_rows = len(chosen)
    n_cols = 6
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(17.5, 2.75 * n_rows),
        gridspec_kw={"width_ratios": [1.85, 1.0, 1.0, 1.0, 1.0, 1.0], "wspace": 0.10, "hspace": 0.28},
    )
    fig.patch.set_facecolor("#ffffff")

    for r_idx, (tag, row) in enumerate(chosen):
        qid = int(row["id"])
        q = VAL_RAW[qid]
        ref_id = q["reference_img_id"]
        tgt_id = q["target_img_id"]
        ext_ids = [gid for gid in q["gt_img_ids"] if gid != tgt_id][:3]

        ax_txt = axes[r_idx, 0]
        ax_txt.axis("off")
        header = f"[{tag}] val id={qid}" if tag != "ANOMALY" else f"[ANOMALY] val id={qid}\n(Ref trùng test id=558)"
        color_hdr = "#b91c1c" if tag == "ANOMALY" else "#1e3a8a"
        ax_txt.text(0.0, 0.96, header, fontsize=10.0, fontweight="bold", color=color_hdr, va="top", transform=ax_txt.transAxes)
        sc_wrapped = textwrap.fill(f"SC: \"{q['shared_concept']}\"", width=36)
        rc_wrapped = textwrap.fill(f"RC: \"{q['relative_caption']}\"", width=36)
        info = f"{sc_wrapped}\n{rc_wrapped}\n|GT| = {len(q['gt_img_ids'])}"
        ax_txt.text(0.0, 0.72, info, fontsize=8.5, color="#0f172a", va="top", transform=ax_txt.transAxes)

        imgs_to_show = [("Ref", ref_id, "#64748b"), ("Target (P1)", tgt_id, "#16a34a")]
        for idx_e, eid in enumerate(ext_ids):
            imgs_to_show.append((f"Ext GT {idx_e+1} (P2)", eid, "#2563eb"))

        for c_idx in range(1, n_cols):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx - 1 < len(imgs_to_show):
                lbl, iid, bcol = imgs_to_show[c_idx - 1]
                fpath = os.path.join(IMG_DIR, COCO_META[iid]["file_name"])
                with Image.open(fpath) as im:
                    im_fit = ImageOps.fit(im.convert("RGB"), (320, 240), method=Image.Resampling.BICUBIC)
                    ax.imshow(im_fit)
                ax.set_title(f"{lbl}: {iid}", fontsize=8.5, color=bcol, fontweight="bold", pad=4)
                for spine in ax.spines.values():
                    spine.set_edgecolor(bcol)
                    spine.set_linewidth(2.8)
            else:
                ax.axis("off")

    fig.suptitle("Bảng Ảnh Mẫu Thực Tế (Visual Contact Sheet): 6 Nhóm Định tính G1–G6 & Bất thường Cross-Split (COCO unlabeled2017)", fontsize=14.0, fontweight="bold", y=0.992)
    plt.subplots_adjust(left=0.02, right=0.985, top=0.955, bottom=0.015)
    plt.savefig(os.path.join(OUT_DIR, "fig08_qualitative_visual_contact_sheet.png"), dpi=250)
    plt.close()


if __name__ == "__main__":
    fig01()
    fig02()
    fig03()
    fig04()
    fig05()
    fig06()
    fig07()
    fig08()
    print("Generated all 8 charts in:", OUT_DIR)
