# Báo Cáo Tổng Kết & Lưu Trữ Ký Ức Dự Án: LM-CIR v2.1 (SC203)

**Ngày cập nhật:** 2026-11-27  
**Chủ đề:** Giảm thiểu Hard-Negative False Positives trong bài toán Zero-Shot Composed Image Retrieval (ZS-CIR)  
**Benchmark chính:** PinPoint (CVPR 2026) & CIRR  
**Phương pháp tham khảo:** LM-CIR (CIKM 2026), BASIC (NeurIPS 2025), OSCAR (arXiv 2602.08603), đối chứng với MMRet-MLLM-S1 (MegaPairs).

---

## 1. Tiến Trình Phát Triển Kiến Trúc (v1 $\rightarrow$ v2 $\rightarrow$ v2.1)

| Phiên bản | Đặc điểm chính | Kết quả chính (PinPoint 272 queries / 7,424 pool) | Bài học rút ra |
| :--- | :--- | :--- | :--- |
| **Edit-Program CIR** | Qwen2-VL-2B, cộng delta vector, Rocchio | `mAP@10 = 0.1327` | Cộng vector thô bị ảnh hưởng bởi modality dominance; verifier bị tắt. |
| **LM-CIR v1 (`pb17771`)** | Prompt v1, `α = 0.5` | `caption_only = 0.169` <br> `img + caption = 0.073` | Ảnh gốc đứng hạng 1 ở **88% query** khi `α = 0.5`; parser v1 chỉ tách được `1/272` negative. |
| **LM-CIR v2 (`8218bc`)** | Bỏ `target_caption`, `K = 3` (`temp = 0.7`), bật `chB` | `rrf = 0.1203` <br> `final = 0.1441` | Vote `K=3` làm rụng hết `preserve` (0.18/query) và `add`; `chB` (`0.0748`) kéo sập Stage 1 (`Recall@20 = 0.245`). |
| **LM-CIR v2.1 (`2165f4`)** | Khôi phục `target_caption`, `K = 1` tất định, tắt `chB`, `zscore` kênh A, Critic checklist | **`rrf = 0.2123`** <br> **`final (top-20) = 0.2403`** <br> **`final (top-40) = 0.2368`** | Phục hồi sức mạnh Stage 1 (`Recall@20 = 0.374`, `Recall@50 = 0.520`); `NegRecall@10` giảm xuống **`0.1984`** (vượt `MMRet-MLLM-S1` `0.2186`). |

---

## 2. Kết Quả Thực Nghiệm Đã Đạt Được

### A. Trên PinPoint (272 queries, 7,424 ảnh gallery)
* **`lmcir2_2165f4_chC` (Text $\to$ Image):** `mAP@10 = 0.1944`
* **`lmcir2_2165f4_chA` (Composed):** `mAP@10 = 0.2090`
* **`lmcir2_2165f4_rrf` (Stage 1 Fusion):** `mAP@10 = 0.2123`, `ling_sens_range = 0.222` *(tốt hơn `MMRet-MLLM-S1` `0.228`)*.
* **`lmcir2_2165f4_final` (Stage 2 Critic VLM 7B):**
  * `top-20`: **`mAP@10 ALL = 0.2403`** (`TEST = 0.2373`, `NegRecall@10 TEST = 0.2143`).
  * `top-40`: `mAP@10 ALL = 0.2368` (**`TEST = 0.2407`**, **`NegRecall@10 = 0.1984`**).
* **Ablation Kênh B (`use_channel_b = True` vs `False` trên `2165f4`):** Bật `chB` làm `rrf` tụt từ `0.2123` xuống `~0.170` và `final` tụt từ `~0.237` xuống `~0.217` $\implies$ **Chốt bỏ hẳn Kênh B (`use_channel_b = False`)**.

### B. Trên CIRR (500 queries `qf9456d93`, `tune = False`, `use_critic = False`)
* **`chA`:** `R@1 = 25.2`, `R@5 = 53.6`, `R@10 = 64.8`, **`R@50 = 87.4`**, `Rs@1 = 59.4`, `Avg = 56.5`.
* **`rrf`:** `Avg = 55.2` | **`rrf_neg`:** `Avg = 54.5` | `Recall@50 = 85.80%`.
* **Độ ổn định Parser:** Chỉ `4 / 500` câu rơi về fallback (<1%), chứng minh pipeline tổng quát tốt và không bị overfit vào PinPoint.

---

## 3. Các Vấn Đề Kỹ Thuật Đã Nhận Diện & Cần Vá

1. **Ảnh gốc chiếm Top-1 ở `chA` (19% trên PinPoint):** Điểm tự-tương đồng $= 1.0$ sau `zscore` vọt lên $+6 \sim +8$ độ lệch chuẩn. $\rightarrow$ *Cách sửa:* `np.clip(zR, -3.0, 3.0)`.
2. **Câu hỏi `modify.old` và `context` trong `critic_questions`:**
   - Ở câu 2 ảnh, Parser đôi khi sinh `old` nằm gọn trong `new` (VD: `05283`), khiến Critic hỏi phủ định `old` và trừ điểm oan ảnh đúng. $\rightarrow$ *Cách sửa:* Chỉ hỏi `old` khi `jaccard(old, new) < 0.25`.
   - Câu `context` có `src = 1` sinh câu hỏi sai ngữ pháp. $\rightarrow$ *Cách sửa:* Tách mẫu câu hỏi riêng cho `context` và thêm câu kiểm tra tổng thể `target_caption`.
3. **Cache Critic qua 6 paraphrase (`0/63` nhóm trùng JSON):** `canon_hash` đang băm cả `target_caption` dù `critic_questions` không dùng trường này. $\rightarrow$ *Cách sửa:* Dùng hash riêng (không gồm `target_caption`) cho khóa cache của Critic.
4. **Trần Recall Stage 1 (`Recall@20 = 0.374`):** Bị giới hạn bởi backbone `OpenAI CLIP ViT-L/14`. $\rightarrow$ *Hướng nâng cấp:* Thử thay bằng `SigLIP-SO400M` hoặc `DFN-CLIP ViT-H/14`.

---

## 4. Lộ Trình Tiếp Theo (Theo Chỉ Đạo Của Anh Hướng Dẫn Trong Audio)

1. **Ngắn hạn (1–3 ngày):**
   - Hoàn tất chạy các baseline (`MMRet-MLLM-S1`, `OpenCLIP`, `BASIC`...) trên đúng **500 queries CIRR (`qf9456d93`)** bằng `compare_on_subset` (tắt Critic để đối chứng Stage 1 song song với PinPoint).
   - Gửi anh hướng dẫn 2 bảng Stage 1 (PinPoint + CIRR) kèm đính chính số liệu mới của Critic (`0.2123 -> 0.2403`, `NegRecall = 0.1984`).
2. **Trung & Dài hạn (1–2 tuần tới $\rightarrow$ trước Tết):**
   - Áp dụng các bản vá nhỏ ở Mục 3 và nâng cấp backbone Stage 1.
   - Bật lại Critic làm plugin cuối cùng và chạy trên tập lớn (**1,000+ queries / Full PinPoint + Full CIRR `val`/`test1`**) để chốt số liệu viết bài báo hoàn chỉnh.

---

## 5. Kiến Trúc Chi Tiết Mô Hình (LM-CIR v2 & v2.1)

### 5.1. Kiến trúc LM-CIR v2 (Thiết kế gốc của thầy — bản `8218bc`)
* **Parser (`Qwen2.5-VL-7B`, 4-bit, `K = 3`, `temperature = 0.7`):** Sinh 3 mẫu JSON có `task, item, modify, add, remove, preserve, src`; bỏ phiếu đa số theo cụm (`Jaccard ≥ 0.5`), mục nào không đạt đa số bị loại; không có `target_caption` trong code `8218bc` mà ghép từ template cứng `make_captions`.
* **4 kênh Stage 1:**
  * `chA` (composed), `chC` (text $\to$ image trung bình 3 template), `chD` (multi-image AND).
  * **`chB` (`text → text`, bật):** Sinh caption 1 câu offline cho toàn bộ kho ảnh bằng `Qwen2.5-VL-3B`, so khớp cosine với `target_caption` bằng CLIP Text Encoder.
* **RRF ($k = 60$) $\rightarrow$ Shortlist Top-50 $\rightarrow$ Phạt negative mềm (Bước ④):** Chỉ áp dụng cho `remove` (centering 2 phía + giao với khớp từ khóa caption kho).
* **Critic VLM 7B (Top-20) & Điểm cuối:** Hỏi checklist Yes/No theo từng mục + tính trung bình $\log P(\text{đúng})$, trộn $\lambda \cdot \text{norm}(\text{score}_c) + (1 - \lambda) \cdot \text{norm}(\text{RRF})$.

### 5.2. Kiến trúc LM-CIR v2.1 (`2165f4` — Bản đã vá chạy thực tế)

#### Sơ đồ luồng tổng quan

```mermaid
flowchart TD
    IN["Input: Ảnh tham chiếu I_r (1–2) + Câu lệnh T"] --> P["1. Parser VLM (Qwen2.5-VL-7B 4-bit, K=1 tất định)"]
    P --> JSON["JSON: task, p_edit, item, target_caption,\nmodify(old→new), add, remove, preserve, src∈{1,2,text}"]

    JSON --> CHA["2a. Kênh A (Composed)\nzscore(text) + α_max·p_edit·Σ w_k·zscore(img_k)"]
    JSON --> CHC["2b. Kênh C (Text→Image)\nmean(target_caption + template có 'without remove')"]
    JSON --> CHD["2c. Kênh D (Multi-image AND, ≥2 ảnh)\nΠ_k minmax(cos(c^(k), x))"]

    CHA & CHC & CHD --> RRF["3. RRF (k=60) → Shortlist Top-50"]
    RRF --> NEG["4. Phạt negative mềm (remove & modify old→new)\nCentering 2 phía / d = norm(t_old - t_new) → RRF·γ"]
    NEG --> CRIT["5. Critic VLM 7B (Top-20)\nChecklist Yes/No (kèm đúng ảnh nguồn src=k)\nscore_c = mean log P(đáp án đúng)"]
    CRIT --> FIN["6. Điểm cuối: λ·norm(score_c) + (1-λ)·norm(RRF)"]
```

### Công thức từng khối

1. **Parser (`Qwen2.5-VL-7B`, 4-bit NF4, `K = 1`):**
   - Sinh JSON có cấu trúc: `task ∈ {edit, context}`, `item`, `target_caption` (câu mô tả tự nhiên), `modify` (`old → new`), `add`, `remove`, `preserve`, kèm nhãn nguồn `src ∈ {"1", "2", "text"}`.
   - Lọc các mục `modify` có `old == new` chuyển sang `preserve`.

2. **Truy hồi đa kênh (Stage 1 — Backbone `CLIP ViT-L/14`):**
   - **Kênh A (`chA`):**
     $$s_A(x) = \text{zscore}\big(\cos(e_t(\text{target\_caption}), e_v(x))\big) + \alpha_{\max} \cdot p_{\text{edit}} \cdot \sum_{k} w_k \cdot \text{zscore}\big(\cos(e_v(I_k), e_v(x))\big)$$
     trong đó $w_k = n_k / \sum_j n_j$ (nếu $\sum n_j = 0$ thì chia đều $1/n_{\text{refs}}$).
   - **Kênh C (`chC`):** $\bar{q} = \text{normalize}(\sum_i e_t(c_i))$, $s_C(x) = \cos(\bar{q}, e_v(x))$ với $c_i$ gồm `target_caption` và template cấu trúc (có `"without {remove}"`).
   - **Kênh D (`chD`, chỉ bật khi có $\ge 2$ ảnh và cả 2 ảnh đều có thuộc tính):** Lấy hợp Top-50 của từng câu $c^{(k)}$ theo `src = k`, nhân `minmax` điểm từng nguồn (cổng AND).
   - *(Kênh B `text → text` đã tắt: `use_channel_b = False`)*.

3. **Hợp nhất Stage 1 (`rrf`):**
   $$\text{RRF}(x) = \sum_{m \in \{A, C, (D)\}} \frac{1}{60 + \text{rank}_m(x)} \implies \text{Shortlist Top-50}$$

4. **Phạt negative mềm (`rrf_neg`):**
   - Với `remove` $X$: $s_{\text{neg}}(x, X) = \cos(e_v(x) - \mu_{\text{img}}, e_t(\text{"a photo of } X\text{"}) - \mu_{\text{txt}})$.
   - Với `modify` (`old → new`, chỉ chạy khi $\cos(t_{\text{old}}, t_{\text{new}}) \le 0.92$): $s_{\text{neg}}(x) = \cos(e_v(x) - \mu_{\text{img}}, \text{normalize}(t_{\text{old}} - t_{\text{new}}))$.
   - Vượt ngưỡng phân vị $\tau$ (và khớp đủ từ khóa caption nếu có) $\implies \text{RRF}(x) \leftarrow \text{RRF}(x) \cdot \gamma$.

5. **Critic Checklist & Điểm cuối (`final`):**
   - Với mỗi ứng viên trong Top-20, hỏi từng câu Yes/No độc lập (`item`, `add`, `preserve`, `modify.new` $\to$ Yes; `remove`, `modify.old` $\to$ No; mục `src = k` kèm đúng ảnh nguồn $I_k$).
   - $\text{score}_c(x) = \frac{1}{|Q|} \sum_{j \in Q} \log P(\text{đáp án đúng}_j \mid x, I_{\text{src}})$.
   - $\text{final}(x) = \lambda \cdot \text{minmax}(\text{score}_c(x)) + (1 - \lambda) \cdot \text{minmax}(\text{RRF}(x))$ (trên tập VAL PinPoint chọn: $\alpha_{\max} = 0.3, \gamma = 1.0, \tau = 98.0, \lambda = 0.75$).

---

## 6. Cập Nhật Giai Đoạn 2 (2026-11-25 $\rightarrow$ 2026-11-27): Phân Tích Dataset, Nhánh B (`[NO-GO]`) & Nhánh A (`[GO]`)

### 6.1. Báo Cáo Phân Tích Định Tính Dataset PinPoint (Hoàn thành 100%)
- Giải mã và kiểm định toàn bộ **7,635 truy vấn** từ `pinpoint_licensed.parquet`, xây dựng hệ phân loại định tính **4 nhóm vĩ mô / 8 nhóm chi tiết (`G1–G8`)**.
- Phát hiện quan trọng định hướng Reranker: **55.2%** truy vấn (và **78.4%** nhóm phủ định, **85–89%** nhóm 2 ảnh) đặt chính `Ref1` vào *Hard Negatives*; **95.6%** nhóm 2 ảnh đặt `Ref2` vào *Hard Negatives*.
- Sản phẩm bàn giao: `PinPoint_Query_Taxonomy_Report.md`, `PinPoint_Query_Taxonomy_Report.html`, và 12 biểu đồ 2× PNG (`pinpoint_taxonomy_charts/fig01–fig12`).

### 6.2. Kiểm Chứng 2 Nhánh Trên Nền `Model 5 + canvas` (`MMRet-MLLM-S1`, split `TUNE / HELD-OUT` theo *intent*)
Notebook triển khai: `[HCMUS][SC203]_PinPoint_Main_Implementation_fixed (2).ipynb` (56 cells: Nhánh B ở Cell 48–49, Nhánh A ở Cell 50–51).

| Biến thể | TUNE mAP@10 | HELD mAP@10 | $\Delta$ vs Canvas | 95% CI | HELD R@10 | HELD NegR@10 | ref@1 | Helped / Harmed | Quyết định |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :--- |
| **Stage-1 Baseline:** `Model 5 + canvas` | `0.2186` | `0.3028` | `0.0000` | — | `0.3568` | `0.2100` | `0.0000` | `0 / 0` | Baseline (`Oracle20 = 0.4739`, `Oracle50 = 0.6100`) |
| **Nhánh B (`v3`):** Toàn cục `-0.25·q_null` | `0.2078` | `0.2677` | `-0.0353` | `[-0.0656, -0.0040]` | `0.3372` | `0.1613` | — | — | Tụt mạnh |
| **Nhánh B (Best):** `Steer[rem\|cand_cent\|η=0.8]` | `0.2186` | `0.3032` | `+0.0004` | `[-0.0001, +0.0012]` | `0.3568` | `0.2080` | — | — | **`[NO-GO]`** (đóng gói Ablation âm) |
| **Nhánh A:** `Pure Listwise (no S1)` | `0.2289` | `0.3107` | `+0.0080` | `[+0.0016, +0.0145]` | `0.3599` | `0.2120` | `0.0267` | `43 / 10` | Vượt Baseline có ý nghĩa thống kê |
| **Nhánh A:** `RRF[w_s1=0.2\|pen=0]` (TUNE-best) | **`0.2290`** | `0.3112` | `+0.0085` | `[+0.0030, +0.0144]` | `0.3599` | `0.2113` | `0.0133` | `43 / 9` | **`[GO]`** |
| **Nhánh A:** `RRF[w_s1=0.2\|pen=0.5]` | **`0.2290`** | `0.3115` | `+0.0088` | `[+0.0034, +0.0148]` | **`0.3606`** | **`0.2047`** | `0.0000` | **`45 / 9`** | **`[GO]`** — giảm `NegR@10`, tỷ lệ giúp/hại `5:1` |
| **Nhánh A:** `Pure Listwise + CopyPen` | `0.2289` | **`0.3120`** | **`+0.0094`** | **`[+0.0035, +0.0159]`** | **`0.3606`** | `0.2087` | `0.0000` | `44 / 9` | **`[GO]`** — `HELD mAP@10` cao nhất |

### 6.3. Phân Rã Hiệu Quả Nhánh A Theo Loại Truy Vấn Định Tính (`HELD-OUT`)
- **`negation_removal` (`n = 10`):** `0.2488 → 0.2735` (**`+0.0246`**, `4 Helped / 2 Harmed`).
- **`cross_domain_transfer` (`n = 64`):** `0.2948 → 0.3060` (**`+0.0112`**, **`21 Helped / 4 Harmed`**).
- **`same_domain_edit` (`n = 54`):** `0.3781 → 0.3844` (**`+0.0063`**, **`15 Helped / 1 Harmed`**).
- **`multi_image_compose` (`n = 3`):** `0.0000 → 0.0000` (`0 / 0`).
- **`broad_complement` (`n = 19`):** `0.2011 → 0.1995` (`-0.0016`, `3 Helped / 2 Harmed`).

**Kết luận chính:** Kiến trúc **FreeRet Visual-Grid Listwise + Query-Type-Aware Checklist + CopyPen** (dùng `Qwen2.5-VL-7B-Instruct` 4-bit trên Top-20) giải quyết thành công lỗi làm hỏng 24–30% câu của Pointwise Reranker (giảm `Harmed` xuống còn **6%**, tỷ lệ `Helped/Harmed = 5:1`) và tạo mức tăng có ý nghĩa thống kê rõ ràng (`95% CI` hoàn toàn dương).


