# Phản Biện Học Thuật & Kiểm Định Tính Khả Thi: Code `DebiasedPLReranker` Của Teammate và Các Ý Tưởng Kế Thừa Từ `LM-CIR v2 / v2.0 (v2.1)`

**Ngày kiểm định:** 2026-11-30  
**Phạm vi & Nguồn đối chứng:** Kiểm định trực tiếp trên notebook phiên bản mới nhất (`[HCMUS][SC203]_PinPoint_Main_Implementation_fixed (2).ipynb`, bao gồm log chạy thật trên **Google Colab A100** của cell `DebiasedPLReranker` và cell `PILOT NHÁNH A`), đối chiếu với kết quả `LM-CIR v2 / v2.1` và chỉ đạo buổi họp tiến độ ngày **28/11/2026**.

---

## Tóm Tắt Phán Quyết (Executive Verdict)

1. **Về code `DebiasedPLReranker` của teammate:** Khung toán học, lịch hoán vị 2D, hàm tối ưu `L-BFGS-B` và hạ tầng cache được cài **rất sạch (~80% giữ nguyên được)**, nhưng đang mắc **1 lỗi kiến trúc chí tử ở `_score_permuted_window`** (dùng nhầm Bi-Encoder `BAAI/BGE-VL-MLLM-S1` để chấm contact-sheet `512×512` không nhãn). Log chạy thật trên Colab A100 chứng minh hệ quả: mới tới `13/272` truy vấn (`5%`) đã mất `7 phút 51 giây` (`36.52s/query`, dự kiến `~2 giờ 45 phút`), cộng thêm `5 phút 27 giây` encode lại Stage-1 dù Cell 46 đã có cache.
2. **Về tính khả thi khi mang các ý tưởng từ `LM-CIR v2 / v2.0 (v2.1)` sang pipeline mới:** **Rất khả thi và cực gọn** — không cần viết lại từ đầu. Log chạy thật của `PILOT NHÁNH A` ngay trong cùng notebook (`Qwen2.5-VL-7B-Instruct` 4-bit, `5.82 GB VRAM`) đã chứng minh việc đưa `Checklist` + `target_summary` + lưới ảnh có nhãn vào MLLM giúp tăng từ `0.3028` lên **`0.3120`** (`+0.0094`, `95% CI [+0.0035, +0.0159]`, `44 Helped / 9 Harmed`).
3. **Hướng ghép tối ưu nhất (0 viết thừa):** Giữ **khung toán học `Derangement + Soft-BT + JSD-gating`** của teammate, thay đúng phần `_score_permuted_window` bằng **1-token Logits `A..F` trên `Qwen2.5-VL-7B` 4-bit** (tái sử dụng `build_stage1_canvas_shortlist`, `make_candidate_grid`, `BranchAVLM`, và cache 272/272 `branch_a_checklist_*.json` đã có sẵn trong notebook).

---

## Phần 1 — Kiểm Định & Phản Biện Code `DebiasedPLReranker` Của Teammate

### 1.1. Bằng chứng từ log chạy thật trên Colab A100 trong Notebook

- **Encode Stage-1 (`Query`):** `34/34 batches [05:27<00:00, 9.71s/it]` — mất thêm `5 phút 27 giây` dù Cell 46 (`UnifiedMLLM`) đã lưu sẵn cache query `emb_*.npz`.
- **Stage-2 Rerank (`DebiasedPLReranker`):** `Rerank: 5% 13/272 [07:51<2:37:39, 36.52s/it]` — bị dừng giữa chừng ở truy vấn thứ 13 vì tốc độ quá chậm (`~36.5s/query`).

### 1.2. Phần RẤT TỐT nên giữ nguyên 100% (~80% code)

- **`make_derangement_schedule` (2D grid-aware):** Tối ưu theo thứ tự từ điển để giảm đồng thời *fixed points* giữa các lượt liên tiếp lẫn trùng lặp cặp ảnh kề ngang–dọc trên lưới 3 cột.
- **Bộ giải toàn cục có gradient giải tích (`jac=True`):** `fit_global_soft_luce` và `fit_global_soft_bt` dùng `L-BFGS-B`, hàm mục tiêu lồi ngặt, nghiệm duy nhất toàn cục.
- **Công cụ hiệu chuẩn & thống kê:** `normalized_entropy`, `normalized_jsd`, `calibrate_tau_nll`.
- **Hạ tầng kỹ thuật & tương thích đa benchmark:** `save_npz_atomic` chống hỏng file cache, tái sử dụng cache gallery `mmret_mllm_s1`, hỗ trợ song song PinPoint & CIRR (`IS_CIRR`, `rerank_heldout_table`), và có sẵn self-test + deterministic dry-run trên CPU.

### 1.3. Lỗi kiến trúc CHÍ TỬ ở `_score_permuted_window`

Trong code hiện tại:
```python
canvas = self._window_canvas([pil_cache[p] for p in ref_paths],
                             [pil_cache[p] for p in ordered_cand_paths])
e_win = self._encode([{"text": text, "image": canvas}], prompt=self.window_prompt)[0]
raw_cos = (self.G[ordered_cand_idxs] @ e_win).astype(np.float32)
```

Ba nguyên nhân kỹ thuật khiến cơ chế này **lệch thiết kế** và gây ra tốc độ `36.52s/query`:

1. **Sai bản chất model (`Model Mismatch`):** `BAAI/BGE-VL-MLLM-S1` là **Bi-Encoder (Embedding Model)** được huấn luyện trên `(1 ảnh gốc + text) -> 1 vector`, **chưa từng được huấn luyện để đọc contact-sheet 7–8 ảnh ghép trong 1 khung `512×512`** (mỗi ô ứng viên chỉ còn `~160×145 px` và không có nhãn `[A]..[F]`).
2. **Hiệu ứng pha loãng về Hard Negative (*Centroid Dilution*):** Bi-Encoder không thực hiện suy luận loại trừ (*reasoning*); khi nhồi 6 ảnh ứng viên vào đầu vào, vector `e_win` bị kéo về **trung bình thị giác** của cả 6 ảnh. Nếu cửa sổ có 5 *Hard Negative* giống nhau và 1 *Positive* khác biệt, `G @ e_win` sẽ chấm điểm cao nhất cho chính cụm *Hard Negative*.
3. **Bẫy thang đo cosine làm `early_exit_rate ≈ 0%`:** Trong Top-30 của `BGE-VL-MLLM-S1`, độ chênh cosine giữa 6 ứng viên thường chỉ `0.02–0.05`. Khi tính `cal_logits = (25.0 * raw_cos) / 1.5`, độ chênh logit chỉ cỡ `0.3–0.8`, khiến phân phối softmax gần như **đều tăm tắp** (`h_norm ≈ 0.95 >> tau_ent = 0.62`). Cổng dừng sớm gần như **không bao giờ kích hoạt**, ép mọi cửa sổ chạy kịch trần `m_max = 5` (`~30` lượt forward/query) và đẩy `fallback_rate -> 100%`.

> **Cách sửa chuẩn:** Giữ `BAAI/BGE-VL-MLLM-S1` làm **Stage-1 Retriever** (đọc trực tiếp từ cache Cell 46 rồi `unload()`), còn **Stage-2 Scorer** trong `_score_permuted_window` phải đổi sang **Generative/Instruction-Tuned MLLM (`Qwen2.5-VL-7B-Instruct` 4-bit)** với 2 ảnh tách biệt (`Ref` `384×384` + lưới `2×3` `768×512` có nhãn `[A]..[F]`) để chạy **1 forward pass** trích `logits[:, -1, token_ids("A".."F")]`.

### 1.4. Bốn bản vá kỹ thuật cần bổ sung cho `DebiasedPLReranker`

| # | Lỗi / Thiếu sót trong code hiện tại | Nguyên nhân & Hậu quả | Bản vá bắt buộc |
| :--- | :--- | :--- | :--- |
| **1. Bẫy đa đáp án (*Multi-Positive Entropy Trap*)** | Gate dùng `h_norm <= tau_ent and jsd_norm <= tau_jsd`; giảm `gamma_b` theo `h_final`; `u_q = mean(window_entropies)`. | Trên PinPoint (`~9` ảnh đúng/query) & CIRCO (`~4.2` ảnh đúng), cửa sổ 1 chứa 3–4 ảnh đúng cùng lúc $\implies$ `h_final` rất cao dù MLLM không nhiễu $\implies$ phạt oan cửa sổ tốt nhất. | Dùng **$\widehat{\text{JSD}}$** (bất nhất giữa các hoán vị) làm tiêu chí chính cho Early-Exit, trọng số $\gamma_b$, và độ bất định fallback `u_q`. |
| **2. Cầu nối thang điểm & Công thức MAP** | Mặc định `a = 1` và `mle_mode = "soft_luce"` trên `np.mean(probs)`. | Với `a = 1`, chỉ 1 lỗi ở ảnh neo làm gãy cầu nối giữa các cửa sổ; trung bình xác suất số học nhạy với *outlier* và kém phân giải hạng 2–6 cho `mAP@10`. | Đổi mặc định sang **`a = 2`** (xáo trộn cả 2 anchor); trừ **bias chữ cái $b_k$** (đo 1 lần trên ảnh trắng) rồi giải **`Soft-BT`** trên **logit trung bình $\bar{z}$**. |
| **3. Cache Ablation & Lỗi `None`** | Khi early-exit thì dừng không lưu các hoán vị sau; `rerank_tune_mask` gọi `sorted(p)`. | Không thể chạy ablation `A0–A6` trên CPU nếu thiếu raw logits của các lượt sau; `sorted(p)` dễ văng `TypeError` nếu `positive_candidates` có `None`. | Thêm cờ `cache_all_perms = True` lưu đủ raw logits $M_{\max} = 5$ hoán vị (tốn GPU 1 lần, chạy mọi ablation trên CPU trong 5 phút). Lọc `[x for x in p if x]` trong `rerank_tune_mask`. |
| **4. Đặc thù CIR & Tận dụng cache Stage-1** | Thiếu `CopyPen` cho `x in Refs(q)`; tự encode lại Stage-1 mất `5m27s`. | Trên PinPoint, `~55%` ảnh gốc là hard negative; tự encode lại lãng phí thời gian khi Cell 46 đã có cache `emb_*.npz`. | Thêm `- kappa_q * I[x in Refs(q)]` vào `s_final` và đọc thẳng cache `UnifiedMLLM` từ Cell 46. |

---

## Phần 2 — Đánh Giá Học Thuật & Tính Khả Thi Của Việc Giữ Ý Tưởng Từ `LM-CIR v2 / v2.0 (v2.1)`

### 2.1. Bằng chứng thực nghiệm nền từ `PILOT NHÁNH A` trong chính Notebook

Kết quả chạy thật của `PILOT NHÁNH A` (`Qwen2.5-VL-7B-Instruct` 4-bit, `5.82 GB VRAM`, `Top-20`, sinh JSON `96 tokens` mất `110.3 phút`) trên nửa `HELD-OUT` (`150` truy vấn PinPoint):

| Biến thể | `TUNE mAP@10` | `HELD mAP@10` | `Δ vs Canvas` | `95% Cluster CI` | `HELD NegR@10` | `ref@1` | `Helped/Harmed` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0. Model 5 + canvas (Baseline)` | `0.2186` | `0.3028` | `0.0000` | — | `0.2100` | `0.0000` | `0/0` |
| `Pure Listwise (no S1)` | `0.2289` | `0.3107` | `+0.0080` | `[+0.0016, +0.0145]` | `0.2120` | `0.0267` | `43/10` |
| `Pure Listwise + CopyPen` | `0.2289` | **`0.3120`** | **`+0.0094`** | **`[+0.0035, +0.0159]`** | `0.2087` | **`0.0000`** | `44/9` |
| `RRF[w_s1=0.2\|pen=0.5]` | `0.2290` | `0.3115` | `+0.0088` | `[+0.0034, +0.0148]` | **`0.2047`** | **`0.0000`** | **`45/9`** |

**Phân rã theo loại truy vấn (`HELD-OUT`):**
- `negation_removal` (`n=10`): `0.2488 -> 0.2735` (**`+0.0246`**, `4 Helped / 2 Harmed`)
- `cross_domain_transfer` (`n=64`): `0.2948 -> 0.3060` (**`+0.0112`**, `21 Helped / 4 Harmed`)
- `same_domain_edit` (`n=54`): `0.3781 -> 0.3844` (**`+0.0063`**, `15 Helped / 1 Harmed`)
- `multi_image_compose` (`n=3`): `0.0000 -> 0.0000` (`0/0`)
- `broad_complement` (`n=19`): `0.2011 -> 0.1995` (**`-0.0016`**, `3 Helped / 2 Harmed`)

### 2.2. Bảng phân loại toàn bộ thành phần của `LM-CIR v2 / v2.0 (v2.1)`

| Nhóm quyết định | Thành phần từ `v2 / v2.1` | Tính khả thi & Lý do chốt |
| :--- | :--- | :--- |
| **GIỮ & CHUYỂN HÓA (4)** | (1) Kỹ thuật đọc 1-token Logit (`Cell 44`)<br>(2) Phân rã phân cực + `src` + `jaccard < 0.25`<br>(3) `target_caption` chuẩn hóa trạng thái đích<br>(4) Định tuyến mềm `p_edit` $\to$ `Context Analysis + Soft Weighting` | Có sẵn phần lớn hạ tầng & cache trong notebook; khắc phục được lỗi chậm (`110.3 phút` $\to$ dự kiến `~20–40 phút`), lỗi `Centroid Dilution`, và giữ chuẩn Zero-Shot. |
| **THỬ CÓ ĐIỀU KIỆN (1)** | Phạt negative bằng vector hiệu `norm(t_old - t_new)` (Bước ④ `v2.1`) | Trên `v2.1`, bước này bị vô hiệu hóa ($\gamma=1.0$) và làm tụt CIRR. Chỉ thử như tín hiệu phụ trong Top-30 cho riêng nhóm `remove`; không giúp hơn Listwise VLM thì bỏ. |
| **BỎ HẲN (4)** | Kênh B (`chB` caption-to-caption); Parser voting `K=3`; Stage-1 `CLIP` + `chA` cộng ảnh gốc; Pointwise `Yes/No` | Đã có bằng chứng thực nghiệm bác bỏ (`chB` tụt điểm, `K=3` rụng `preserve`, `CLIP R@20 = 0.374`, Pointwise gây `Harmed` 24–30%). |

### 2.3. Phân tích tính khả thi & Phản biện *Devil's Advocate* cho 4 ý tưởng giữ lại

#### Ý tưởng 1: Kỹ thuật đọc 1-token Logit trực tiếp (`log P(token)` từ Cell 44)
- **Khả thi kỹ thuật:** **Rất cao (Ưu tiên #1).** Chuyển từ sinh JSON 96-token (`model.generate`) sang **1 forward pass** lấy `logits[:, -1, token_ids("A".."F")]` trên lưới `2×3` (`768×512 px`, mỗi ô `256×256` kèm huy hiệu `[A]..[F]`) + ảnh `Ref` tách riêng (`384×384`). Tổng `~650 visual tokens` $\implies$ `< 8.5 GB VRAM` trên T4 15GB, nhanh hơn **3–5×** so với Nhánh A (`110.3 phút`).
- **Rủi ro & Cách khóa:** LLM có thiên kiến chọn một số chữ cái (VD: thích `A`/`B` hơn `E`/`F`). Khắc phục bằng cách trừ **letter-token prior bias $b_k$** đo 1 lần trên ảnh trắng (*content-free input*) khi nạp model.

#### Ý tưởng 2: Phân rã phân cực (`must_have / must_keep / must_not_have`) + `src` + `jaccard < 0.25`
- **Khả thi kỹ thuật:** **Có sẵn 90% (`0 giây` GPU để test ablation).** Notebook đã cache đủ **272/272 câu** trong `branch_a_checklist_*.json`. Vì 1-token Logit Listwise không sinh *Chain-of-Thought* trong từng cửa sổ, việc nhúng bản phân rã 3 dòng này vào prompt giúp đẩy bước suy luận ra ngoài vòng lặp 14–18 lượt gọi MLLM.
- **Phản biện:** Cần chứng minh bản phân rã này thực sự giúp ích ngay cả khi đã dùng MLLM mạnh. Chỉ cần chạy 1 dòng ablation đối chứng trực tiếp: `Raw Instruction` vs. `Raw Instruction + Checklist Φ(q)` (sau đó bổ sung thẻ `[Img1]/[Img2]` từ `src` và bộ lọc `jaccard(old, new) < 0.25`).

#### Ý tưởng 3: `target_caption` (Mô tả trạng thái đích chuẩn hóa)
- **Khả thi kỹ thuật:** **Có sẵn 100% cache** dưới trường `target_summary` trong `branch_a_checklist_*.json`.
- **Cách dùng an toàn vs. Rủi ro:**
  - *Dùng trong prompt Stage-2 Reranker:* **An toàn 100%**, không tốn thêm GPU, giúp co phương sai giữa 6 paraphrase (`ling_sens`, vốn là điểm mạnh của `v2.1` với `0.222` vs `MMRet` `0.228`).
  - *Dùng mở rộng truy hồi Stage-1 cho `context 2/3`:* **Không bật mặc định** để tránh bẫy *"Frankenstein Pipeline"*; chỉ thử đo trần riêng trên nhóm `broad_complement` (`n=19`) xem có lật được `-0.0016` thành dương hay không.

#### Ý tưởng 4: Định tuyến mềm (`p_edit` $\to$ `Context Analysis + Soft Weighting`)
- **Khả thi & Phản biện *Devil's Advocate* (Rủi ro Overfitting):**
  - Nhóm chỉ đạo ngày 28/11 muốn phân rã PinPoint theo từng nhóm (`add`, `remove`, `edit`, `context 1, 2, 3`) và mềm hóa `if-else` bằng `confidence score`.
  - **Cảnh báo cỡ mẫu nhỏ:** Trên `HELD-OUT` 272q, `multi_image_compose` chỉ có `n = 3`, `Negation` có `n = 6`, `broad_complement` có `n = 19`. Nếu đặt 6 cặp trọng số $(\beta_c, \kappa_c)$ tự do cho từng nhóm sẽ bị Reviewer bắt bẻ là **ngụy trang `if-else` và overfit vào PinPoint**.
  - **Cách khóa chặt (tính tổng quát 100%):** Khóa cứng cấu trúc tối giản chỉ dùng **2 trục mềm phổ quát**:
    1. $\overline{\text{JSD}}_q$ (bất định hoán vị của Reranker) $\longrightarrow$ điều khiển trọng số fallback $\beta_q$ về Stage-1.
    2. $p_{\text{ref\_trap}}$ (xác suất ảnh gốc là hard negative, suy từ `Context Analysis`) $\longrightarrow$ điều khiển trọng số phạt sao chép `CopyPen` $\kappa_q$ (`s_final = (1 - β_q) * z(s_BT) + β_q * z(r_S1) - κ_q * I[x in Refs(q)]`).

---

## Phần 3 — Lộ Trình Ghép Gọn Nhất Trong Notebook & Checklist Kiểm Định

Không cần xây thêm hệ thống phức tạp; chỉ cần hợp nhất trực tiếp **2 cell đã có trong notebook**:
- **Từ cell teammate (`DebiasedPLReranker`):** Lấy `make_derangement_schedule`, `normalized_jsd`, `calibrate_tau_nll`, `fit_global_soft_bt`, `save_npz_atomic`, và cấu trúc `IS_CIRR`.
- **Từ cell Nhánh A (`PILOT NHÁNH A`):** Lấy `build_stage1_canvas_shortlist` (`0s` Stage-1 từ Cell 46), `make_candidate_grid` (`2×3` có nhãn `[A]..[F]`), `BranchAVLM` (`Qwen2.5-VL-7B` 4-bit), và `branch_a_checklist_*.json` (đã cache 272/272 câu).

### Checklist kiểm định (Go / No-Go Gates)
1. **CPU Synthetic Simulation (15 phút, 0s GPU):** Xác nhận trên kịch bản *multi-positive* (3–4 ảnh đúng ở cửa sổ 1) rằng `JSD`-only không phạt oan Window 1 như `H+JSD`, và `Soft-BT (z̄)` thắng `Soft-Luce (p_bar)`.
2. **Colab Smoke Test (5 truy vấn, ~1–2 phút):** Peak VRAM `< 10 GB` trên T4, logits `A..F` phân tách rõ (không phẳng đều như `BGE-VL-MLLM-S1`), `early_exit_rate > 30%`, nhanh hơn $\ge 3\times$ so với Nhánh A cũ.
3. **Full 272q PinPoint + Cache Raw Logits ($M_{\max} = 5$):**
   - Đạt `HELD-OUT mAP@10 > 0.3120` với `95% Cluster Bootstrap CI > 0`.
   - Xuất bảng **rã theo từng phân nhóm** (`add`, `remove`, `edit`, `context 1, 2, 3`, `multi_image`) theo đúng yêu cầu buổi họp 28/11.
   - Chạy toàn bộ bảng Ablation (`A0–A6` + `Raw` vs. `Checklist Φ(q)` + `Soft` vs. `Hard`) trên **CPU trong ~5 phút**.
4. **Đối chứng tổng quát (đóng băng siêu tham số, không tune lại):** Chạy sang **CIRR (`500q` / `full val`)**, **CIRCO `val`**, và cắm cùng Reranker lên thêm **2 backbone Stage-1 khác** (`MMRet-CLIP-L`, `MetaCLIP2`).
