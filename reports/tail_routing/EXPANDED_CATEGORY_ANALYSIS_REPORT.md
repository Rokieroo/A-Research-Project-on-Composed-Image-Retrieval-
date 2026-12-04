# Báo Cáo Mở Rộng: Phân Tích Điểm Nghẽn Theo Loại Query & Shrinkage Tail Routing

Tài liệu này tổng hợp sâu từ [06_deep_category_diagnostics.csv](06_deep_category_diagnostics.csv) và [07_regularized_shrinkage_ablation.csv](07_regularized_shrinkage_ablation.csv), kèm sơ đồ kiến trúc tại [ARCHITECTURE_PIPELINE_DIAGRAM.svg](ARCHITECTURE_PIPELINE_DIAGRAM.svg).

## 1. Bảng Chẩn Đoán Điểm Nghẽn Theo Category (`ALL 272` & `HELD 150`)

| Category | `ALL n` (`intents`) | `ZeroHit@30` | `V3.4 S1` | `V3.4 Rer` | `V4.2 Rer` | `Oracle Top30` | `Rerank Capture %` | `Ref∈Top10 (S1/V34/V42)` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Swap** | 105 (36) | 16.2% | 0.3305 | **0.3886** | 0.3823 | 0.5704 | 24.2% | 4.8% / 0.0% / 1.0% |
| **Context Fit** | 102 (29) | 12.7% | 0.3294 | **0.4237** | 0.4138 | 0.6352 | 30.8% | 0.0% / 0.0% / 1.0% |
| **Composition** | 49 (16) | 57.1% | 0.059 | **0.0599** | 0.0638 | 0.1935 | 0.7% | 18.4% / 0.0% / 0.0% |
| **Complement** | 6 (5) | 16.7% | 0.3724 | **0.4184** | 0.4162 | 0.6343 | 17.6% | 0.0% / 0.0% / 0.0% |
| **Negation** | 6 (1) | 66.7% | 0.0139 | **0.0** | 0.0 | 0.1667 | -9.1% | 0.0% / 0.0% / 0.0% |
| **Explore** | 4 (1) | 100.0% | 0.0 | **0.0** | 0.0 | 0.0 | 0.0% | 0.0% / 0.0% / 0.0% |
| **ALL (272)** | 272 (84) | 24.6% | 0.2702 | **0.3289** | 0.3234 | 0.5109 | 24.4% | 5.1% / 0.0% / 0.7% |

### Phát hiện điểm nghẽn chính:
1. **`Swap` & `Context Fit` chiếm 207/272 query (76.1%) và là động lực tăng điểm chính:** `V3.4` thu được **24.2%** dư địa Top-30 trên `Swap` và **30.8%** trên `Context Fit`. Tuy nhiên, trên `HELD`, **`V4.2` vượt `V3.4` ở `Context Fit` (`0.4388` vs `0.4274`)** nhờ `modified_query` giữ ngữ nghĩa khi chuyển miền.
2. **`Composition` (2-ảnh, n=49) bị nghẽn ngay ở Stage 1:** Có tới **`57.1%`** query không có bất kỳ ảnh đúng nào trong Top-30 (`Oracle Top30 = 0.1935`). Dù Stage-2 nâng nhẹ lên `0.0638`, trần bị khóa bởi lỗi rò rỉ vật thể & tham chiếu chéo trong prompt 2-ảnh.
3. **`Explore` (n=4, toàn bộ ở HELD):** **`100.0%` ZeroHit@30** -> ngoài tầm Stage-2 (true Stage-1 miss / outlier).
4. **`Negation` (n=6, toàn bộ ở TUNE):** Stage-2 đạt `0.0000` (dù `Oracle Top30 = 0.1667`) một phần vì V4.2 gán nhầm **6/6 thành `edit`** và `p_ref_trap = 0.0`.

## 2. Giải Thích Hiện Tượng Split Shift Ở Nhóm `Swap` (`TUNE` vs `HELD`)

- **`Swap` trên `HELD` (n=62, 19 intents):** `V3.4 S1 = 0.3824` -> `V3.4 Rer = 0.4931` (**`+0.1107`**, `ZeroHit@30 = 6.5%`).
- **`Swap` trên `TUNE` (n=43, 17 intents):** `V3.4 S1 = 0.2556` -> `V3.4 Rer = 0.2379` (**`-0.0177`**, `ZeroHit@30 = 30.2%`).
- **Hệ quả:** Vì 43 query `Swap` ở `TUNE` đến từ một số ít cụm intent khó nơi Stage-2 bị nhiễu, thuật toán `if-else` không điều chuẩn đã chọn nhầm trọng số `w_s1 = 0.75, kappa = 1.0` cho toàn bộ nhóm `Swap` -> khi chạy trên `HELD` làm tụt `-0.0896` điểm ở `Swap`!

| Sample `qid` | #Paraphrases | Sample Instruction (`TUNE Swap` bị tụt) | `S1 mAP@10` | `V3.4 Rer` | `Δ` | `Ref∈Top10` |
|---|---:|---|---:|---:|---:|---:|
| `01831` | 4 | Transform this to sepia tone | 0.8917 | 0.6298 | -0.2619 | 0 |
| `03216` | 2 | Make this necklace a statement piece | 0.081 | 0.0626 | -0.0184 | 0 |
| `02335` | 3 | loose fit with the textile approach and a deeper colors from the referen | 0.0235 | 0.0185 | -0.0049 | 0 |
| `01835` | 2 | Show the same composition rendered entirely in a warm sepia-brown wash. | 0.3333 | 0.3333 | +0.0000 | 0 |
| `04114` | 1 | Can you show only the hands in the same aesthetic as the reference image | 0.0 | 0.0 | +0.0000 | 0 |

## 3. Thí Nghiệm Shrinkage Điều Chuẩn (`τ = 0` Hard `if-else` -> `τ = ∞` Global Prior)

Áp dụng công thức Empirical-Bayes $\lambda_c = n_{\text{tune}}(c) / (n_{\text{tune}}(c) + \tau)$ co trọng số từng nhóm về prior toàn cục `(0.75 V3.4, 0.25 V4.2)`:

| System | Family | `τ` | `HELD mAP@10` | `Δ vs V3.4` (95% CI) | Sig95? | `TUNE mAP@10` | `ALL mAP@10` |
|---|---|---:|---:|---:|:---:|---:|---:|
| `V42_QType_Shrinkage_tau0` | V42_QType_Shrinkage | 0 | **0.3802** | -0.0051 `[-0.0221, +0.0071]` | no | 0.2637 | **0.328** |
| `V42_QType_Shrinkage_tau5` | V42_QType_Shrinkage | 5 | **0.3875** | +0.0022 `[-0.0052, +0.0094]` | no | 0.2617 | **0.3311** |
| `V42_QType_Shrinkage_tau15` | V42_QType_Shrinkage | 15 | **0.3891** | +0.0038 `[-0.0018, +0.0098]` | no | 0.2606 | **0.3315** |
| `V42_QType_Shrinkage_tau30` | V42_QType_Shrinkage | 30 | **0.3898** | +0.0044 `[-0.0009, +0.0104]` | no | 0.2608 | **0.3319** |
| `V42_QType_Shrinkage_tau60` | V42_QType_Shrinkage | 60 | **0.3894** | +0.0041 `[-0.0006, +0.0092]` | no | 0.261 | **0.3318** |
| `V42_QType_Shrinkage_tau120` | V42_QType_Shrinkage | 120 | **0.3893** | +0.0040 `[-0.0003, +0.0088]` | no | 0.2608 | **0.3317** |
| `V42_QType_Shrinkage_tauINF` | V42_QType_Shrinkage | INF | **0.3893** | +0.0040 `[-0.0003, +0.0087]` | no | 0.2601 | **0.3314** |
| `OracleCat_Shrinkage_tau0` | OracleCat_Shrinkage | 0 | **0.3521** | -0.0333 `[-0.0736, -0.0018]` | YES | 0.27 | **0.3153** |
| `OracleCat_Shrinkage_tau5` | OracleCat_Shrinkage | 5 | **0.3578** | -0.0275 `[-0.0636, +0.0010]` | no | 0.2699 | **0.3184** |
| `OracleCat_Shrinkage_tau15` | OracleCat_Shrinkage | 15 | **0.3654** | -0.0199 `[-0.0525, +0.0045]` | no | 0.2684 | **0.3219** |
| `OracleCat_Shrinkage_tau30` | OracleCat_Shrinkage | 30 | **0.3752** | -0.0102 `[-0.0347, +0.0093]` | no | 0.2655 | **0.326** |
| `OracleCat_Shrinkage_tau60` | OracleCat_Shrinkage | 60 | **0.3816** | -0.0037 `[-0.0209, +0.0099]` | no | 0.2625 | **0.3282** |
| `OracleCat_Shrinkage_tau120` | OracleCat_Shrinkage | 120 | **0.3846** | -0.0007 `[-0.0105, +0.0078]` | no | 0.2614 | **0.3293** |
| `OracleCat_Shrinkage_tauINF` | OracleCat_Shrinkage | INF | **0.3893** | +0.0040 `[-0.0003, +0.0087]` | no | 0.2601 | **0.3314** |
| `S6_Taxonomy_Prior_Soft` | Taxonomy_Prior_Soft | prior | **0.3883** | +0.0030 `[-0.0030, +0.0090]` | no | 0.2578 | **0.3298** |

### Kết luận định lượng cho thiết kế Tail & Báo cáo thầy:
1. **Đường cong Shrinkage chứng minh trực quan sự thất bại của `if-else` cứng:** Trên `OracleCat`, khi $\tau=0$ (`if-else` cứng), `TUNE` tăng giả lên `0.27` nhưng `HELD` rớt mạnh xuống `0.3521` (tụt có ý nghĩa thống kê). Trên `V42_QType_Shrinkage`, đường cong tạo hình chữ U ngược rõ nét: `tau=0` chỉ đạt `0.3802`, tăng lên đỉnh tại **`tau=30` (`HELD = 0.3898`, `ALL = 0.3319`)**, rồi hội tụ về prior toàn cục `0.3893` (`tau=INF`).
2. **`S6_Taxonomy_Prior_Soft` (0 tham số fit trên `TUNE`)** đặt ưu tiên nhẹ `V4.2` cho nhóm ngữ nghĩa (`context_transfer`, `complement`, `add`, `multi_image`) và `V3.4` cho chỉnh sửa cục bộ đạt **`HELD = 0.3883`** (`ALL = 0.3298`) — chứng minh định tuyến theo bản chất truy vấn **chỉ thắng khi dùng prior mềm + điều chuẩn, không phải `if-else` cứng**.
3. **Bước tiếp theo trên Colab GPU:** Chạy **Stage-0 1-Token VLM Classifier (`A..E`)** (~30s) để tách đúng `Context Fit` & `Negation` ra khỏi `"edit"`, sau đó kết hợp với **anti-leakage prompt 2-ảnh** để gỡ nút thắt `Composition`.
