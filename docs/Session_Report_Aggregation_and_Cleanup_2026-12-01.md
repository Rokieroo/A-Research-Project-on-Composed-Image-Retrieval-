# Báo cáo Tổng kết Phiên làm việc: Tổng hợp Kết quả Thực nghiệm & Dọn dẹp Workspace (2026-12-01)

## 1. Tổng quan phiên chạy
- **Ngày thực hiện**: `2026-12-01`
- **Mục tiêu**:
  1. Gom toàn bộ kết quả chạy model và các attempt trên **PinPoint** và **CIRR** từ local và Google Drive về một cấu trúc thư mục phân cấp thống nhất (`experiments/`), giữ nguyên payload JSON gốc để tương thích với pipeline chuẩn hóa của teammate.
  2. Xuất bảng tổng hợp metrics (`pinpoint_summary.csv`, `cirr_summary.csv`), báo cáo xếp hạng (`leaderboard_report.md`) và file truy vết nguồn gốc (`manifest.json`).
  3. Dọn dẹp toàn bộ file/thư mục rời tại `d:\Workspace\SC203` vào các thư mục chuyên biệt (`docs/`, `reports/taxonomy/`, `scripts/`, `notebooks/`, `archive/`).
- **Nguồn dữ liệu đầu vào**:
  - **Local**: `PinPoint_Multimodel_Results/PinPoint_MultiModel/results/qaed5045a_pool_0efcc207/` (52 file JSON kết quả PinPoint; 58 file ở tầng ngoài đã kiểm tra trùng MD5 100% với `results/`).
  - **Google Drive — `PinPoint_MultiModel`** (`1C09yBFYPnp8RMZ2y3933ZkwKpJ2ok3R_`): tải bổ sung **5 file JSON** mới hơn chưa có ở local, `metrics_qaed5045a_pool_0efcc207.csv` (56 dòng), và **4 file CSV** trong `statistics/qaed5045a_pool_0efcc207/` (`1kBCC-Necl_bys9Y5z8pTJSN92yY_krp_`).
  - **Google Drive — `CIRR_MultiModel`** (`15xkzbwC1le-GBD6Br8tQYVFf9PixzJD0`): tải toàn bộ **21 file JSON** kết quả từ `results/qbf9e7c30_val_98471652/` (`1cij5e3UQDZdYMqC6mUiU6f-eu_KvjXna`), `metrics_cirr_val_qbf9e7c30.csv` (21 dòng), `queries_val_qbf9e7c30.json` và 7 file `ketqua_*.csv`.

---

## 2. Thống kê dữ liệu đã tổng hợp trong `experiments/`
- **Tổng số file kết quả chuẩn hóa**: **78 file JSON** (`manifest.json`), tất cả giữ nguyên cấu trúc gốc `{query_id: {"retrieved_items": [...]}}`.
  - **PinPoint** (`experiments/pinpoint/`): **57 file JSON** (272 queries/file, gallery `pool_0efcc207` gồm 7,424 ảnh) thuộc **13 họ model**:
    - Baselines (7 họ × 3 mode `combined`, `image_only`, `text_only`): `basic_siglip_vitb16`, `hint_vitb16_contextualized`, `siglip2_base_patch16_224`, `openclip_vit_b32_laion2b`, `edit_program_verify_cir`, `mmret_clip_large`, `mmret_mllm_s1`.
    - `lmcir_v1_vit_l14`: 6 attempts (8 file).
    - `lmcir_v2`: 3 attempts theo `parse_version` & `chB` (17 file).
    - `unified_mllm`: 3 attempts (6 file).
    - `freeret_listwise`: 1 attempt (`attempt_01__branch_a/combined.json`).
    - `pl_rerank`: 1 attempt (2 file: `combined`, `reranked`).
    - `qwen7b_rerank`: 1 attempt (2 file: `combined`, `reranked`).
    - `_artifacts/`: giữ nguyên các file cache/trung gian (`lmcir2_parse_*.json`, `lmcir2_critic_834518.json`, `lmcir2_gallery_captions_*.json`, `queries_qaed5045a.json`, `failed_queries_*.csv`, `metrics_qaed5045a_pool_0efcc207.csv`, `benchmark_metrics_summary.csv`).
  - **CIRR (Val)** (`experiments/cirr/`): **21 file JSON** (4,181 queries/file) thuộc **7 model** × 3 mode (`combined`, `image_only`, `text_only`):
    - `apple_dfn_clip_base`, `basic_siglip_vitb16`, `hint_vitb16_contextualized`, `metaclip2_worldwide_b16`, `mmret_clip_large`, `mmret_mllm_s1`, `siglip2_base_patch16_224`.
    - `_artifacts/`: `queries_val_qbf9e7c30.json`, 7 file `ketqua_*.csv` và `metrics_cirr_val_qbf9e7c30.csv`.
  - **Tổng hợp & Thống kê** (`experiments/summary/`):
    - `pinpoint_summary.csv` (56 dòng, sắp xếp giảm dần theo `mAP@10`).
    - `cirr_summary.csv` (21 dòng, sắp xếp giảm dần theo `Avg`).
    - `leaderboard_report.md` (báo cáo xếp hạng & so sánh cross-dataset).
    - `pinpoint_statistics/` (`01_overall_summary.csv`, `02_per_query_metrics.csv`, `03_pairwise_comparison.csv`, `04_hard_queries_and_diffs.csv`).

---

## 3. Điểm nhấn Kết quả Thực nghiệm

### 3.1. PinPoint (Top runs theo `mAP@10`)
| # | Model Family | Attempt | Mode | mAP@10 | mAP@10_noNeg | R@10 | R@50 | NegRecall@10 | P@10 |
|---:|---|---|---|---|---|---:|---:|---:|---:|
| 1 | `qwen7b_rerank` | `attempt_01__2026-12-01__w6-5_a1_M2-5_soft_bt_t1.5_b0.35_rw-augment_concat` | `reranked` | **0.3191** | 0.3455 | 0.3586 | 0.5442 | 0.1818 | 0.2717 |
| 2 | `unified_mllm` | `attempt_03__2026-11-26__K0_l0.25_g0_const_concat` | `reranked` | **0.2678** | 0.2975 | 0.3329 | 0.5173 | 0.1833 | 0.2404 |
| 3 | `qwen7b_rerank` | `attempt_01__2026-12-01__w6-5_a1_M2-5_soft_bt_t1.5_b0.35_rw-augment_concat` | `combined` | **0.2650** | 0.3081 | 0.3284 | 0.5442 | 0.2197 | 0.2386 |
| 4 | `pl_rerank` | `attempt_01__2026-11-30__w6_a1_M2-5_soft_luce_t1.5_l0_concat` | `combined` | **0.2648** | 0.3076 | 0.3277 | 0.5450 | 0.2197 | 0.2379 |
| 5 | `unified_mllm` | `attempt_01__2026-11-23__K0_l0_g0_off_avg` | `combined` / `reranked` | **0.2625** | 0.3058 | 0.3264 | 0.5367 | 0.2186 | 0.2353 |
| 6 | `mmret_mllm_s1` | `attempt_01__2026-11-09__baseline` | `combined` | **0.2622** | 0.3053 | 0.3268 | 0.5371 | 0.2186 | 0.2357 |

**Tiến triển theo họ attempt**:
- `lmcir_v1_vit_l14`: cao nhất `mAP@10 = 0.2120` tại `attempt_06__2026-11-09__caption_l0.3_critic/reranked`.
- `lmcir_v2`: cao nhất `mAP@10 = 0.2368` tại `attempt_02__2026-11-16__parse_2165f4/final__reranked`.
- `unified_mllm`: cao nhất `mAP@10 = 0.2678` tại `attempt_03__2026-11-26__K0_l0.25_g0_const_concat/reranked`.
- `pl_rerank`: cao nhất `mAP@10 = 0.2648` tại `attempt_01__2026-11-30__.../combined`.
- `qwen7b_rerank`: cao nhất `mAP@10 = 0.3191` tại `attempt_01__2026-12-01__.../reranked`.
- `freeret_listwise` (`attempt_01__branch_a/combined.json`): đã tải và lưu JSON kết quả từ Drive; chưa có dòng tương ứng trong `metrics_qaed5045a_pool_0efcc207.csv`.

### 3.2. CIRR Validation (`combined` mode)
| # | Model Family | R@1 | R@5 | R@10 | R@50 | Rs@1 | Rs@2 | Rs@3 | Avg |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `mmret_mllm_s1` | 48.31 | 78.76 | 87.18 | 96.70 | 77.47 | 91.41 | 96.20 | **78.12** |
| 2 | `mmret_clip_large` | 41.04 | 72.30 | 81.63 | 94.95 | 69.39 | 85.39 | 93.28 | **70.84** |
| 3 | `siglip2_base_patch16_224` | 34.66 | 63.76 | 75.32 | 92.63 | 61.30 | 79.86 | 90.10 | **62.53** |
| 4 | `apple_dfn_clip_base` | 30.95 | 62.57 | 74.74 | 93.33 | 58.65 | 78.57 | 89.07 | **60.61** |
| 5 | `metaclip2_worldwide_b16` | 25.40 | 54.13 | 67.35 | 88.33 | 54.92 | 75.51 | 87.47 | **54.52** |
| 6 | `basic_siglip_vitb16` | 26.91 | 56.85 | 70.17 | 90.46 | 51.06 | 72.73 | 85.36 | **53.96** |
| 7 | `hint_vitb16_contextualized` | 22.67 | 51.40 | 64.63 | 87.37 | 54.84 | 75.99 | 87.08 | **53.12** |

### 3.3. So sánh Cross-Dataset (5 Model chạy trên cả PinPoint & CIRR, `combined`)
| Model Family | PinPoint mAP@10 | PinPoint R@10 | PinPoint NegRecall@10 | CIRR R@1 | CIRR R@5 | CIRR Rs@1 | CIRR Avg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mmret_mllm_s1` | 0.2622 | 0.3268 | 0.2186 | 48.31 | 78.76 | 77.47 | 78.12 |
| `mmret_clip_large` | 0.1725 | 0.2671 | 0.3437 | 41.04 | 72.30 | 69.39 | 70.84 |
| `siglip2_base_patch16_224` | 0.0588 | 0.1177 | 0.5778 | 34.66 | 63.76 | 61.30 | 62.53 |
| `hint_vitb16_contextualized` | 0.1162 | 0.1983 | 0.3058 | 22.67 | 51.40 | 54.84 | 53.12 |
| `basic_siglip_vitb16` | 0.0951 | 0.1930 | 0.4569 | 26.91 | 56.85 | 51.06 | 53.96 |

---

## 4. Cấu trúc `experiments/` & Dọn dẹp thư mục gốc `d:\Workspace\SC203`

```text
d:\Workspace\SC203\
├── experiments/
│   ├── manifest.json
│   ├── summary/
│   │   ├── pinpoint_summary.csv
│   │   ├── cirr_summary.csv
│   │   ├── leaderboard_report.md
│   │   └── pinpoint_statistics/       # 01..04_*.csv
│   ├── pinpoint/
│   │   ├── _artifacts/
│   │   └── <model_family>/<attempt_dir>/<mode>.json   (57 files)
│   └── cirr/
│       ├── _artifacts/
│       └── <model_family>/attempt_01__2026-11-17__val/<mode>.json  (21 files)
├── docs/                              # 16 tài liệu .md, .pdf, In-class01.html
├── reports/taxonomy/                  # Báo cáo taxonomy CIRR/CIRCO/PinPoint + *_taxonomy_charts/
├── scripts/                           # 4 file .py + circo_audit_scripts/
├── notebooks/                         # [HCMUS][SC203]_PinPoint_Main_Implementation_fixed (2).ipynb
├── archive/                           # 2 file .zip + bản thô PinPoint_Multimodel_Results/
├── pinpoint-dataset/                  # Giữ nguyên ở root
├── cirr-dataset/                      # Giữ nguyên ở root
├── circo-dataset/                     # Giữ nguyên ở root
├── Multimedia/                        # Giữ nguyên ở root
└── .venv/                             # Giữ nguyên ở root
```

---

## 5. Kết quả Kiểm tra & Audit
- **Tính toàn vẹn JSON**: 57/57 file PinPoint (272 queries/file) và 21/21 file CIRR (4,181 queries/file) đều parse JSON thành công.
- **Đối chiếu `manifest.json`**: 78/78 đường dẫn đích tồn tại trên đĩa và khớp MD5 100%.
- **File tổng hợp**: `pinpoint_summary.csv` (56 dòng), `cirr_summary.csv` (21 dòng), `leaderboard_report.md` và 4 file trong `pinpoint_statistics/` đều hợp lệ.
- **Dọn dẹp thư mục gốc**: 41 mục đã được di chuyển, root `d:\Workspace\SC203` còn **0 file rời**.
- **Liên kết HTML**: 30/30 thẻ `<img src=...>` trong `reports/taxonomy/*_Query_Taxonomy_Report.html` đều trỏ tới file ảnh tồn tại.
- **Lưu ý / Edge case**: `experiments/pinpoint/freeret_listwise/attempt_01__branch_a/combined.json` chưa có dòng metrics tương ứng trong `metrics_qaed5045a_pool_0efcc207.csv`, nên trường `metrics` trong `manifest.json` được ghi nhận là `null`.
