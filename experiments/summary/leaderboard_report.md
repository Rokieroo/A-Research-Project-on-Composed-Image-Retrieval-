# Tổng hợp Kết quả Thực nghiệm PinPoint & CIRR

- **PinPoint**: 65 file JSON kết quả (62 dòng metrics trong `metrics_qaed5045a_pool_0efcc207.csv`, 3 file `branch_a_freeret_listwise__combined.json`, `v33_b45_40__reranked.json`, `v33_b50_45__reranked.json` chưa có dòng trong CSV).

- **CIRR (Val)**: 21 file JSON kết quả (7 model × 3 mode: `combined`, `image_only`, `text_only`).


## 1. PinPoint Leaderboard (Top 20 theo `mAP@10`)

| # | Model Family | Attempt | Mode | mAP@10 | mAP@10_noNeg | R@10 | R@50 | NegRecall@10 | P@10 |
|---:|---|---|---|---|---|---:|---:|---:|---:|
| 1 | `qwen7b_rerank` | `attempt_05__2026-12-01__v34_w6-5_a1_M2-5_soft_bt_t1.5_b0.35-0.45_rw-augment_decomp` | `reranked` | 0.3276 | 0.3540 | 0.3683 | 0.5473 | 0.1844 | 0.2776 |
| 2 | `qwen7b_rerank` | `attempt_06__2026-12-01__v42_w6-5_jsd_cs_soft_bt_t1.5_b0.35-0.45_decomp` | `reranked` | 0.3219 | 0.3500 | 0.3635 | 0.5475 | 0.1810 | 0.2728 |
| 3 | `qwen7b_rerank` | `attempt_01__2026-12-01__w6-5_a1_M2-5_soft_bt_t1.5_b0.35_rw-augment_concat` | `reranked` | 0.3191 | 0.3455 | 0.3586 | 0.5442 | 0.1818 | 0.2717 |
| 4 | `qwen7b_rerank` | `attempt_02__2026-12-01__v33_w6-5_a1_M2-5_soft_bt_t1.5_b0.25-0.15_rw-augment_decomp` | `reranked` | 0.3079 | 0.3331 | 0.3565 | 0.5473 | 0.1797 | 0.2713 |
| 5 | `qwen7b_rerank` | `attempt_02__2026-12-01__v33_w6-5_a1_M2-5_soft_bt_t1.5_b0.25-0.15_rw-augment_decomp` | `combined` | 0.2688 | 0.3136 | 0.3308 | 0.5473 | 0.2274 | 0.2430 |
| 6 | `qwen7b_rerank` | `attempt_05__2026-12-01__v34_w6-5_a1_M2-5_soft_bt_t1.5_b0.35-0.45_rw-augment_decomp` | `combined` | 0.2688 | 0.3136 | 0.3308 | 0.5473 | 0.2274 | 0.2430 |
| 7 | `unified_mllm` | `attempt_03__2026-11-26__K0_l0.25_g0_const_concat` | `reranked` | 0.2678 | 0.2975 | 0.3329 | 0.5173 | 0.1833 | 0.2404 |
| 8 | `qwen7b_rerank` | `attempt_06__2026-12-01__v42_w6-5_jsd_cs_soft_bt_t1.5_b0.35-0.45_decomp` | `combined` | 0.2671 | 0.3127 | 0.3301 | 0.5475 | 0.2293 | 0.2423 |
| 9 | `qwen7b_rerank` | `attempt_01__2026-12-01__w6-5_a1_M2-5_soft_bt_t1.5_b0.35_rw-augment_concat` | `combined` | 0.2650 | 0.3081 | 0.3284 | 0.5442 | 0.2197 | 0.2386 |
| 10 | `pl_rerank` | `attempt_01__2026-11-30__w6_a1_M2-5_soft_luce_t1.5_l0_concat` | `combined` | 0.2648 | 0.3076 | 0.3277 | 0.5450 | 0.2197 | 0.2379 |
| 11 | `unified_mllm` | `attempt_01__2026-11-23__K0_l0_g0_off_avg` | `combined` | 0.2625 | 0.3058 | 0.3264 | 0.5367 | 0.2186 | 0.2353 |
| 12 | `unified_mllm` | `attempt_01__2026-11-23__K0_l0_g0_off_avg` | `reranked` | 0.2625 | 0.3058 | 0.3264 | 0.5367 | 0.2186 | 0.2353 |
| 13 | `mmret_mllm_s1` | `attempt_01__2026-11-09__baseline` | `combined` | 0.2622 | 0.3053 | 0.3268 | 0.5371 | 0.2186 | 0.2357 |
| 14 | `pl_rerank` | `attempt_01__2026-11-30__w6_a1_M2-5_soft_luce_t1.5_l0_concat` | `reranked` | 0.2601 | 0.2920 | 0.3154 | 0.5450 | 0.2054 | 0.2335 |
| 15 | `unified_mllm` | `attempt_03__2026-11-26__K0_l0.25_g0_const_concat` | `combined` | 0.2409 | 0.2717 | 0.3159 | 0.5173 | 0.1763 | 0.2283 |
| 16 | `lmcir_v2` | `attempt_02__2026-11-16__parse_2165f4` | `final__reranked` | 0.2368 | 0.2633 | 0.3016 | 0.5203 | 0.1984 | 0.2309 |
| 17 | `lmcir_v2` | `attempt_03__2026-11-17__parse_2165f4_chB` | `final__reranked` | 0.2169 | 0.2435 | 0.2810 | 0.5027 | 0.2086 | 0.2235 |
| 18 | `lmcir_v2` | `attempt_02__2026-11-16__parse_2165f4` | `rrf__combined` | 0.2123 | 0.2508 | 0.2695 | 0.5203 | 0.2361 | 0.2173 |
| 19 | `lmcir_v2` | `attempt_02__2026-11-16__parse_2165f4` | `rrf_neg__combined` | 0.2123 | 0.2508 | 0.2695 | 0.5203 | 0.2361 | 0.2173 |
| 20 | `lmcir_v1_vit_l14` | `attempt_06__2026-11-09__caption_l0.3_critic` | `reranked` | 0.2120 | 0.2386 | 0.2590 | 0.4899 | 0.1851 | 0.2110 |

### Ghi chú theo nhóm Attempt trên PinPoint

- **`qwen7b_rerank`** (8 runs): cao nhất `mAP@10 = 0.3276` tại `attempt_05__2026-12-01__v34_w6-5_a1_M2-5_soft_bt_t1.5_b0.35-0.45_rw-augment_decomp/reranked` (`R@10 = 0.3683`, `NegRecall@10 = 0.1844`).
- **`pl_rerank`** (2 runs): cao nhất `mAP@10 = 0.2648` tại `attempt_01__2026-11-30__w6_a1_M2-5_soft_luce_t1.5_l0_concat/combined` (`R@10 = 0.3277`, `NegRecall@10 = 0.2197`).
- **`unified_mllm`** (6 runs): cao nhất `mAP@10 = 0.2678` tại `attempt_03__2026-11-26__K0_l0.25_g0_const_concat/reranked` (`R@10 = 0.3329`, `NegRecall@10 = 0.1833`).
- **`mmret_mllm_s1`** (3 runs): cao nhất `mAP@10 = 0.2622` tại `attempt_01__2026-11-09__baseline/combined` (`R@10 = 0.3268`, `NegRecall@10 = 0.2186`).
- **`lmcir_v2`** (17 runs): cao nhất `mAP@10 = 0.2368` tại `attempt_02__2026-11-16__parse_2165f4/final__reranked` (`R@10 = 0.3016`, `NegRecall@10 = 0.1984`).
- **`lmcir_v1_vit_l14`** (8 runs): cao nhất `mAP@10 = 0.2120` tại `attempt_06__2026-11-09__caption_l0.3_critic/reranked` (`R@10 = 0.2590`, `NegRecall@10 = 0.1851`).
- **`freeret_listwise`** (`attempt_01__branch_a/combined.json`): đã lưu file JSON kết quả từ Drive, hiện chưa có dòng tương ứng trong `metrics_qaed5045a_pool_0efcc207.csv`.

## 2. CIRR Validation Leaderboard (`combined` mode)

| # | Model Family | R@1 | R@5 | R@10 | R@50 | Rs@1 | Rs@2 | Rs@3 | Avg |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `mmret_mllm_s1` | 48.31 | 78.76 | 87.18 | 96.70 | 77.47 | 91.41 | 96.20 | **78.12** |
| 2 | `mmret_clip_large` | 41.04 | 72.30 | 81.63 | 94.95 | 69.39 | 85.39 | 93.28 | **70.84** |
| 3 | `siglip2_base_patch16_224` | 34.66 | 63.76 | 75.32 | 92.63 | 61.30 | 79.86 | 90.10 | **62.53** |
| 4 | `apple_dfn_clip_base` | 30.95 | 62.57 | 74.74 | 93.33 | 58.65 | 78.57 | 89.07 | **60.61** |
| 5 | `metaclip2_worldwide_b16` | 25.40 | 54.13 | 67.35 | 88.33 | 54.92 | 75.51 | 87.47 | **54.52** |
| 6 | `basic_siglip_vitb16` | 26.91 | 56.85 | 70.17 | 90.46 | 51.06 | 72.73 | 85.36 | **53.96** |
| 7 | `hint_vitb16_contextualized` | 22.67 | 51.40 | 64.63 | 87.37 | 54.84 | 75.99 | 87.08 | **53.12** |

### CIRR So sánh theo Mode (`combined` vs `text_only` vs `image_only`)

| Model Family | Combined Avg | Text-only Avg | Image-only Avg | Combined R@1 | Text-only R@1 |
|---|---:|---:|---:|---:|---:|
| `mmret_mllm_s1` | 78.12 | 70.50 | 23.39 | 48.31 | 36.35 |
| `mmret_clip_large` | 70.84 | 70.96 | 24.18 | 41.04 | 36.45 |
| `siglip2_base_patch16_224` | 62.53 | 63.08 | 24.23 | 34.66 | 30.52 |
| `apple_dfn_clip_base` | 60.61 | 59.35 | 24.83 | 30.95 | 25.78 |
| `metaclip2_worldwide_b16` | 54.52 | 55.55 | 22.94 | 25.40 | 23.06 |
| `basic_siglip_vitb16` | 53.96 | 61.74 | 24.12 | 26.91 | 29.94 |
| `hint_vitb16_contextualized` | 53.12 | 52.93 | 22.54 | 22.67 | 19.52 |

## 3. So sánh Cross-Dataset (5 Model chạy trên cả PinPoint & CIRR, `combined`)

| Model Family | PinPoint mAP@10 | PinPoint R@10 | PinPoint NegRecall@10 | CIRR R@1 | CIRR R@5 | CIRR Rs@1 | CIRR Avg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mmret_mllm_s1` | 0.2622 | 0.3268 | 0.2186 | 48.31 | 78.76 | 77.47 | 78.12 |
| `mmret_clip_large` | 0.1725 | 0.2671 | 0.3437 | 41.04 | 72.30 | 69.39 | 70.84 |
| `siglip2_base_patch16_224` | 0.0588 | 0.1177 | 0.5778 | 34.66 | 63.76 | 61.30 | 62.53 |
| `hint_vitb16_contextualized` | 0.1162 | 0.1983 | 0.3058 | 22.67 | 51.40 | 54.84 | 53.12 |
| `basic_siglip_vitb16` | 0.0951 | 0.1930 | 0.4569 | 26.91 | 56.85 | 51.06 | 53.96 |
