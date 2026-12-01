import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
CIRR_DIR = BASE_DIR / "cirr-dataset"
CAP_DIR = CIRR_DIR / "captions"
DEV_IMG_DIR = CIRR_DIR / "images" / "dev"
OUT_DIR = BASE_DIR / "cirr_taxonomy_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STATS_PATH = BASE_DIR / "cirr_dataset_stats.json"
CSV_PATH = BASE_DIR / "cirr_queries_classified.csv"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cbd5e1"
plt.rcParams["axes.linewidth"] = 0.8

PALETTE_G = {
    "G1": "#2563eb",
    "G2": "#0891b2",
    "G3": "#dc2626",
    "G4": "#16a34a",
    "G5": "#9333ea",
    "G6": "#ea580c",
    "G7": "#64748b",
}

SHORT_G = {
    "G1": "G1: Thuộc tính & Ngoại hình",
    "G2": "G2: Số lượng & Phép đếm",
    "G3": "G3: Phủ định & Loại bỏ",
    "G4": "G4: Thêm đối tượng mới",
    "G5": "G5: Tư thế & Hành động",
    "G6": "G6: Bối cảnh & Bố cục",
    "G7": "G7: Đổi đối tượng / Mở",
}


def fig01_splits_and_soft(stats):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    splits = ["train", "val", "test1"]
    q_counts = [stats["split_overview"][s]["num_queries"] for s in splits]
    i_counts = [stats["split_overview"][s]["num_split_images"] for s in splits]

    x = np.arange(len(splits))
    w = 0.36
    b1 = ax1.bar(x - w / 2, q_counts, w, label="Số truy vấn (Triplets)", color="#2563eb")
    b2 = ax1.bar(x + w / 2, i_counts, w, label="Số ảnh duy nhất (Images)", color="#0d9488")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s}\n({stats['split_overview'][s]['pct_of_total']}%)" for s in splits], fontsize=10)
    ax1.set_ylabel("Số lượng", fontsize=10)
    ax1.set_title(f"Phân bổ Truy vấn & Ảnh theo Split (Tổng: {stats['total_queries']:,} queries / {stats['total_images_all_splits']:,} ảnh)", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 300, f"{int(h):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Right: target_soft weight distribution on train & val
    weights = ["1.0", "0.5", "0.2", "-1.0"]
    w_labels = ["1.0\n(Tương đương)", "0.5\n(Một phần)", "0.2\n(Liên quan nhẹ)", "-1.0\n(Khác biệt rõ)"]
    train_w = [stats["soft_weight_dist"]["train"].get(k, 0) for k in weights]
    val_w = [stats["soft_weight_dist"]["val"].get(k, 0) for k in weights]
    x2 = np.arange(len(weights))
    b3 = ax2.bar(x2 - w / 2, train_w, w, label=f"train ({stats['split_overview']['train']['pct_with_target_soft']}% có soft)", color="#3b82f6")
    b4 = ax2.bar(x2 + w / 2, val_w, w, label=f"val ({stats['split_overview']['val']['pct_with_target_soft']}% có soft)", color="#f59e0b")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(w_labels, fontsize=9.5)
    ax2.set_ylabel("Số nhãn target_soft", fontsize=10)
    ax2.set_title("Phân bố Trọng số target_soft (test1 bị ẩn nhãn)", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for rect in list(b3) + list(b4):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 250, f"{int(h):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig01_cirr_splits_and_soft_targets.png", dpi=200)
    plt.close(fig)


def fig02_taxonomy(stats):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=200)
    gs = sorted(stats["taxonomy_summary"].keys())
    counts = [stats["taxonomy_summary"][g]["count_all"] for g in gs]
    pcts = [stats["taxonomy_summary"][g]["pct_all"] for g in gs]
    labels = [SHORT_G[g] for g in gs]
    colors = [PALETTE_G[g] for g in gs]

    y = np.arange(len(gs))[::-1]
    bars = ax1.barh(y, counts, color=colors, height=0.62)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.set_xlabel("Số lượng truy vấn (Toàn bộ 3 splits)", fontsize=10)
    ax1.set_title(f"Phân loại Định tính Phép biến đổi G1–G7 (N = {stats['total_queries']:,})", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_xlim(0, max(counts) * 1.22)
    for rect, p in zip(bars, pcts):
        w = rect.get_width()
        ax1.text(w + 150, rect.get_y() + rect.get_height() / 2, f"{int(w):,} ({p:.2f}%)", va="center", fontsize=8.5, fontweight="bold")

    # Right: per-split % comparison
    splits = ["train", "val", "test1"]
    sp_colors = {"train": "#2563eb", "val": "#f59e0b", "test1": "#10b981"}
    h = 0.24
    for idx, sp in enumerate(splits):
        vals = [stats["taxonomy_summary"][g]["per_split"][sp]["pct"] for g in gs]
        offset = (1 - idx) * h
        ax2.barh(y + offset, vals, height=h, label=sp, color=sp_colors[sp])
    ax2.set_yticks(y)
    ax2.set_yticklabels(gs, fontsize=9.5)
    ax2.set_xlabel("Tỷ lệ trong split (%)", fontsize=10)
    ax2.set_title("Độ ổn định phân bố G1–G7 giữa train / val / test1", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, loc="lower right")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig02_qualitative_taxonomy_G1_G7.png", dpi=200)
    plt.close(fig)


def fig03_img_set(stats):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=200)
    # Left: Fanout distribution on val & train (normalized %)
    fan_val = stats["img_set_stats"]["val"]["fanout_distribution"]
    fan_tr = stats["img_set_stats"]["train"]["fanout_distribution"]
    keys = sorted(set(fan_val.keys()) | set(fan_tr.keys()), key=int)
    v_tot = sum(fan_val.values())
    t_tot = sum(fan_tr.values())
    v_pct = [fan_val.get(k, 0) / v_tot * 100 for k in keys]
    t_pct = [fan_tr.get(k, 0) / t_tot * 100 for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    ax1.bar(x - w / 2, t_pct, w, label=f"train (mean={stats['img_set_stats']['train']['fanout_mean']})", color="#2563eb")
    ax1.bar(x + w / 2, v_pct, w, label=f"val (mean={stats['img_set_stats']['val']['fanout_mean']})", color="#f59e0b")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{k} câu" for k in keys], fontsize=8.5)
    ax1.set_ylabel("Tỷ lệ img_set (%)", fontsize=10)
    ax1.set_title("Phân bố Số truy vấn dùng chung một img_set (Fan-out)", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Right: NLVR2 set diversity inside each img_set (val & train)
    nl_val = stats["img_set_stats"]["val"]["nlvr_distinct_sets_per_img_set"]
    nl_tr = stats["img_set_stats"]["train"]["nlvr_distinct_sets_per_img_set"]
    nkeys = sorted(set(nl_val.keys()) | set(nl_tr.keys()), key=int)
    nv_pct = [nl_val.get(k, 0) / v_tot * 100 for k in nkeys]
    nt_pct = [nl_tr.get(k, 0) / t_tot * 100 for k in nkeys]
    x2 = np.arange(len(nkeys))
    b1 = ax2.bar(x2 - w / 2, nt_pct, w, label="train", color="#0d9488")
    b2 = ax2.bar(x2 + w / 2, nv_pct, w, label="val", color="#8b5cf6")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{k} NLVR2 set" for k in nkeys], fontsize=9)
    ax2.set_ylabel("Tỷ lệ img_set (%)", fontsize=10)
    ax2.set_title("Số chủ đề NLVR2 gốc bên trong mỗi img_set (6 ảnh)", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        if h > 1.0:
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig03_img_set_anatomy_and_fanout.png", dpi=200)
    plt.close(fig)


def fig04_linguistic(stats, df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=200)
    gs = sorted(stats["taxonomy_summary"].keys())
    ref_dep = [stats["taxonomy_summary"][g]["ref_dependent_pct"] for g in gs]
    text_only = [stats["taxonomy_summary"][g]["text_only_solvable_pct"] for g in gs]
    y = np.arange(len(gs))[::-1]

    ax1.barh(y, ref_dep, color="#2563eb", height=0.6, label="Phụ thuộc ảnh gốc (Reference-Dependent)")
    ax1.barh(y, text_only, left=ref_dep, color="#f59e0b", height=0.6, label="Tiềm năng giải bằng văn bản (Self-Contained)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([SHORT_G[g] for g in gs], fontsize=9)
    ax1.set_xlabel("Tỷ lệ (%)", fontsize=10)
    ax1.set_title(f"Độ phụ thuộc Ảnh gốc vs. Text-Only (Tổng Text-only: {stats['linguistic_stats']['overall_text_only_solvable_pct']}%)", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.5)
    ax1.set_xlim(0, 100)
    for yi, rd, to in zip(y, ref_dep, text_only):
        ax1.text(rd / 2, yi, f"{rd:.1f}%", va="center", ha="center", color="white", fontsize=8, fontweight="bold")
        if to >= 10:
            ax1.text(rd + to / 2, yi, f"{to:.1f}%", va="center", ha="center", color="#0f172a", fontsize=8, fontweight="bold")

    # Right: Word count histogram by split
    for sp, col in [("train", "#2563eb"), ("val", "#f59e0b"), ("test1", "#10b981")]:
        sub = df[df["split"] == sp]["word_count"]
        ax2.hist(sub.clip(upper=35), bins=range(1, 37), density=True, alpha=0.4, label=f"{sp} (mean={sub.mean():.2f})", color=col)
    ax2.set_xlabel("Độ dài câu lệnh (số từ, cắt ngưỡng hiển thị ở 35)", fontsize=10)
    ax2.set_ylabel("Mật độ xác suất", fontsize=10)
    ax2.set_title("Phân bố Độ dài Câu lệnh theo Split", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig04_text_only_solvability_and_length.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig05_attrs_heatmap(stats):
    gs = sorted(stats["taxonomy_summary"].keys())
    attrs = list(stats["linguistic_stats"]["attr_overall"].keys())
    mat = np.array([[stats["linguistic_stats"]["attr_by_group_pct"][g][a] for a in attrs] for g in gs])

    fig, ax = plt.subplots(figsize=(13.5, 6.0), dpi=200)
    sns.heatmap(
        mat, annot=True, fmt=".1f", cmap="YlGnBu",
        xticklabels=attrs, yticklabels=[SHORT_G[g] for g in gs],
        cbar_kws={"label": "Tỷ lệ xuất hiện (%)"}, ax=ax, linewidths=0.5
    )
    ax.set_title("Ma trận 7 Nhóm Biến đổi (G1–G7) × 10 Chiều Thuộc tính Thị giác–Ngôn ngữ (%)", fontsize=12, fontweight="bold", pad=12)
    plt.xticks(rotation=25, ha="right", fontsize=9.5)
    plt.yticks(fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig05_10_visual_attributes_heatmap.png", dpi=200)
    plt.close(fig)


def fig06_visual_geometry(stats):
    vg = stats["visual_geometry"]
    gs = sorted(vg["by_group"].keys())
    sim_th = [vg["by_group"][g]["sim_ref_th_mean"] for g in gs]
    sim_dm = [vg["by_group"][g]["sim_ref_dist_mean"] for g in gs]
    inv_mean = [vg["by_group"][g]["inverted_mean_pct"] for g in gs]
    inv_max = [vg["by_group"][g]["inverted_max_pct"] for g in gs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), dpi=200)
    x = np.arange(len(gs))
    w = 0.35
    b1 = ax1.bar(x - w / 2, sim_th, w, label="cos(Ref, Target Hard)", color="#2563eb")
    b2 = ax1.bar(x + w / 2, sim_dm, w, label="cos(Ref, TB 4 Distractors)", color="#94a3b8")
    ax1.axhline(vg["intra_img_set_pairwise_sim_mean"], color="#0d9488", linestyle="--", linewidth=1.2, label=f"Intra-img_set TB ({vg['intra_img_set_pairwise_sim_mean']:.3f})")
    ax1.axhline(vg["random_corpus_pairwise_sim_mean"], color="#dc2626", linestyle=":", linewidth=1.2, label=f"Random Corpus TB ({vg['random_corpus_pairwise_sim_mean']:.3f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(gs, fontsize=10)
    ax1.set_ylabel("Cosine Similarity (OpenCLIP ViT-B-32)", fontsize=10)
    ax1.set_title(f"Hình học Không gian Thị giác trên Split val (Δ_vis TB = {vg['delta_vis_mean']:+.4f})", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_ylim(0, max(max(sim_th), max(sim_dm)) * 1.18)

    b3 = ax2.bar(x - w / 2, inv_mean, w, label="Δ_vis < 0 (TB Distractor > Target)", color="#f59e0b")
    b4 = ax2.bar(x + w / 2, inv_max, w, label="Max Distractor > Target", color="#dc2626")
    ax2.set_xticks(x)
    ax2.set_xticklabels(gs, fontsize=10)
    ax2.set_ylabel("Tỷ lệ truy vấn bị đảo chiều (%)", fontsize=10)
    ax2.set_title(f"Tỷ lệ Nghịch đảo Thị giác (Mean: {vg['inverted_mean_pct']}%, Max: {vg['inverted_max_pct']}%)", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax2.set_ylim(0, 98)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for rect in list(b3) + list(b4):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig06_visual_embedding_geometry.png", dpi=200)
    plt.close(fig)


def fig07_corpus_hygiene(stats):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=200)
    splits = ["train", "val", "test1"]
    ca = stats["corpus_anatomy"]

    # Left: Corpus anatomy (normalized % of split images)
    roles = ["unique_ref", "pure_img_set_distractor_only", "unused_orphan_images"]
    r_labels = ["Tham gia làm Reference", "Chỉ làm Distractor trong img_set", "Không dùng làm Ref/Distractor"]
    r_colors = ["#2563eb", "#f59e0b", "#94a3b8"]
    x = np.arange(len(splits))
    bottom = np.zeros(len(splits))
    for role, lbl, col in zip(roles, r_labels, r_colors):
        vals = [ca[s][role] / ca[s]["total_images"] * 100 for s in splits]
        ax1.bar(x, vals, bottom=bottom, width=0.5, label=lbl, color=col)
        for xi, b, v in zip(x, bottom, vals):
            if v > 4:
                ax1.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += np.array(vals)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s}\n({ca[s]['total_images']:,} ảnh)" for s in splits], fontsize=9.5)
    ax1.set_ylabel("Tỷ lệ ảnh trong Corpus (%)", fontsize=10)
    ax1.set_title("Giải phẫu Vai trò Ảnh trong Corpus theo Split", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=8.5)

    # Right: Hygiene audit counts (train + val)
    hy = stats["hygiene_audit"]
    items = [
        ("Cặp (Ref, Target) trùng lặp\n(train + val)", hy["train"]["duplicate_directed_pairs"] + hy["val"]["duplicate_directed_pairs"]),
        ("Cặp đảo chiều (A→B & B→A)\n(train + val)", hy["train"]["reciprocal_pairs"] + hy["val"]["reciprocal_pairs"]),
        ("Câu lệnh trùng văn bản\n(train + val + test1)", hy["train"]["exact_duplicate_captions"] + hy["val"]["exact_duplicate_captions"] + hy["test1"]["exact_duplicate_captions"]),
        ("Câu siêu ngắn ≤ 3 từ\n(train + val + test1)", hy["train"]["ultra_short_captions_le3_words"] + hy["val"]["ultra_short_captions_le3_words"] + hy["test1"]["ultra_short_captions_le3_words"]),
        ("Ref == Target Hard\n(train + val)", hy["train"]["ref_eq_target_hard"] + hy["val"]["ref_eq_target_hard"]),
        ("Ảnh val hỏng / thiếu\n(trên 2.297 ảnh)", hy["val_images_missing"] + hy["val_images_corrupt"]),
    ]
    lbls = [i[0] for i in items][::-1]
    vals = [i[1] for i in items][::-1]
    y2 = np.arange(len(lbls))
    b = ax2.barh(y2, vals, color=["#16a34a" if v == 0 else "#dc2626" for v in vals], height=0.55)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbls, fontsize=9)
    ax2.set_xlabel("Số lượng ghi nhận", fontsize=10)
    ax2.set_title("Kiểm toán Vệ sinh Dữ liệu (Dataset Hygiene Audit)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_xlim(0, max(vals) * 1.22 if max(vals) > 0 else 10)
    for rect in b:
        w = rect.get_width()
        ax2.text(w + max(vals) * 0.02, rect.get_y() + rect.get_height() / 2, f"{int(w):,}", va="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig07_corpus_anatomy_and_hygiene_audit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig08_sampling_bias(stats):
    sb = stats["sampling_bias_500_vs_val"]
    gs = sorted(sb["groups"].keys())
    p500 = [sb["groups"][g]["sub500_pct"] for g in gs]
    pf = [sb["groups"][g]["full_val_pct"] for g in gs]
    diffs = [sb["groups"][g]["diff_pp"] for g in gs]
    pvals = [sb["groups"][g]["p_val"] for g in gs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=200)
    x = np.arange(len(gs))
    w = 0.36
    ax1.bar(x - w / 2, p500, w, label=f"Tập con 500 đầu (n={sb['sub500_n']})", color="#f59e0b")
    ax1.bar(x + w / 2, pf, w, label=f"Full val (n={sb['full_val_n']:,})", color="#2563eb")
    ax1.set_xticks(x)
    ax1.set_xticklabels(gs, fontsize=10)
    ax1.set_ylabel("Tỷ lệ (%)", fontsize=10)
    ax1.set_title(f"So sánh Phân bố G1–G7: 500 câu đầu vs. Full val (χ²={sb['chi2_group_dist']}, p={sb['chi2_p_val']})", fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    cols = ["#dc2626" if pv < 0.05 else "#64748b" for pv in pvals]
    b = ax2.bar(x, diffs, color=cols, width=0.52)
    ax2.axhline(0, color="#0f172a", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(gs, fontsize=10)
    ax2.set_ylabel("Chênh lệch (điểm % = 500 - Full val)", fontsize=10)
    ax2.set_title("Độ lệch Lấy mẫu theo Nhóm (Đỏ: p < 0.05)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for rect, d, pv in zip(b, diffs, pvals):
        y_pos = d + (0.25 if d >= 0 else -0.45)
        ax2.text(rect.get_x() + rect.get_width() / 2, y_pos, f"{d:+.2f}pp\n(p={pv:.3f})", ha="center", va="center", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig08_sampling_bias_500_vs_val.png", dpi=200)
    plt.close(fig)


def fig09_cirr_vs_pinpoint(stats):
    # Compare intrinsic structural metrics of CIRR (from stats JSON) vs PinPoint (verified from PinPoint_Query_Taxonomy_Report.md)
    metrics = [
        ("Tỷ lệ Phủ định / Loại bỏ (%)", stats["taxonomy_summary"]["G3"]["pct_all"], 11.09),
        ("Tỷ lệ Phụ thuộc Ảnh gốc (%)", stats["linguistic_stats"]["overall_ref_dependent_pct"], 89.63),
        ("Tỷ lệ Đa ảnh Tham chiếu (%)", 0.0, 11.72),
        ("Tỷ lệ Xung đột / Trùng nhãn (%)", round((stats["img_set_stats"]["train"]["queries_with_soft_pos_distractor_pct"] + stats["img_set_stats"]["val"]["queries_with_soft_pos_distractor_pct"]) / 2, 2), 4.06),
        ("Tỷ lệ Nghịch đảo Thị giác Δ<0 (%)", stats["visual_geometry"]["inverted_mean_pct"], 49.0),
    ]
    # Use exact clean labels
    labels = [
        "Nhóm Phủ định / Loại bỏ (%)",
        "Ngôn ngữ phụ thuộc ảnh gốc (%)",
        "Truy vấn Đa ảnh tham chiếu (%)",
        "Nhiễu nhãn (Soft≥0.5 Dist vs Pos∩Neg) (%)",
        "Tỷ lệ Tập con 6 ảnh (Subset Eval) (%)",
    ]
    cirr_vals = [
        stats["taxonomy_summary"]["G3"]["pct_all"],
        stats["linguistic_stats"]["overall_ref_dependent_pct"],
        0.0,
        stats["img_set_stats"]["val"]["queries_with_soft_pos_distractor_pct"],
        100.0,
    ]
    pp_vals = [
        11.09,   # G2 Negation in PinPoint_Query_Taxonomy_Report.md
        89.63,   # 100 - 10.37 (M3 open queries)
        11.72,   # is_single == False (895/7635)
        4.06,    # Pos ∩ Neg != empty (310/7635)
        0.0,     # PinPoint uses full corpus 109,600 without 6-image subset
    ]

    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=200)
    y = np.arange(len(labels))[::-1]
    h = 0.35
    b1 = ax.barh(y + h / 2, cirr_vals, height=h, label=f"CIRR (N={stats['total_queries']:,}, Corpus val={stats['split_overview']['val']['num_split_images']:,})", color="#2563eb")
    b2 = ax.barh(y - h / 2, pp_vals, height=h, label="PinPoint (N=7.635, Corpus=109.600)", color="#0d9488")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("Tỷ lệ (%)", fontsize=10)
    ax.set_title("Đối chiếu Cấu trúc Nội tại: CIRR (ICCV 2021) vs. PinPoint (CVPR 2026)", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_xlim(0, 114)
    for rect in list(b1) + list(b2):
        w = rect.get_width()
        ax.text(w + 1.2, rect.get_y() + rect.get_height() / 2, f"{w:.2f}%", va="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig09_cirr_vs_pinpoint_comparison.png", dpi=200)
    plt.close(fig)


def fig10_contact_sheet(stats):
    val_caps = json.load(open(CAP_DIR / "cap.rc2.val.json", encoding="utf-8"))
    by_pid = {x["pairid"]: x for x in val_caps}
    ex_map = stats["contact_sheet_examples"]

    row_specs = [(g, ex_map[g], SHORT_G[g]) for g in sorted(SHORT_G.keys())]
    row_specs.append(("EDGE_SOFT", ex_map["edge_soft_pos_distractor"], "Biên 1: Distractor mang soft ≥ 0.5"))
    row_specs.append(("EDGE_INV", ex_map["edge_visual_inversion"], "Biên 2: Nghịch đảo thị giác (Δ_vis < 0)"))

    nrows = len(row_specs)
    ncols = 6  # Ref + Target Hard + 4 Distractors
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 2.35 * nrows), dpi=180)

    for r_idx, (tag, pid, title_prefix) in enumerate(row_specs):
        item = by_pid[pid]
        ref = item["reference"]
        th = item["target_hard"]
        mems = item["img_set"]["members"]
        dists = [m for m in mems if m != ref and m != th][:4]
        t_soft = item.get("target_soft", {})

        slots = [("Reference", ref, "#2563eb")] + [("Target Hard", th, "#16a34a")]
        for di, d in enumerate(dists):
            sc = t_soft.get(d, None)
            lbl = f"Distractor {di+1}" + (f" [soft={sc}]" if sc is not None else "")
            col = "#f59e0b" if (sc is not None and sc >= 0.5) else "#cbd5e1"
            slots.append((lbl, d, col))

        for c_idx, (slbl, iid, border_col) in enumerate(slots):
            ax = axes[r_idx, c_idx]
            img_path = DEV_IMG_DIR / f"{iid}.png"
            im = Image.open(img_path).convert("RGB")
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(border_col)
                spine.set_linewidth(2.5 if border_col != "#cbd5e1" else 1.0)
            ax.set_title(slbl, fontsize=8, fontweight="bold" if border_col != "#cbd5e1" else "normal", pad=3)

        cap_txt = item["caption"]
        if len(cap_txt) > 95:
            cap_txt = cap_txt[:92] + "..."
        axes[r_idx, 0].set_ylabel(f"{title_prefix}\n#{pid}\n\"{cap_txt}\"", fontsize=7.5, rotation=0, ha="right", va="center", labelpad=12)

    fig.suptitle("Bảng Ảnh Mẫu Thực Tế CIRR (Split val): Reference – Target Hard – 4 Distractors trong img_set", fontsize=13, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.96, bottom=0.02, hspace=0.35, wspace=0.08)
    fig.savefig(OUT_DIR / "fig10_visual_contact_sheet.png", dpi=180)
    plt.close(fig)


def main():
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(CSV_PATH)
    fig01_splits_and_soft(stats)
    fig02_taxonomy(stats)
    fig03_img_set(stats)
    fig04_linguistic(stats, df)
    fig05_attrs_heatmap(stats)
    fig06_visual_geometry(stats)
    fig07_corpus_hygiene(stats)
    fig08_sampling_bias(stats)
    fig09_cirr_vs_pinpoint(stats)
    fig10_contact_sheet(stats)
    print(f"[CHARTS] Generated 10 figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
