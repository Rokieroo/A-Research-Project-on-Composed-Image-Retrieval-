# Tài Liệu Tổng Hợp & Bàn Giao Kỹ Thuật: Trích Xuất Ý Tưởng `LM-CIR v2/v2.1`, Kiểm Định Code `DebiasedPLReranker` & Định Hướng Sau Buổi Họp 28/11

**Ngày lập:** 2026-11-30  
**Mục đích:** Tổng hợp toàn bộ các ý tưởng lõi có thể tái sử dụng từ `LM-CIR v2 / v2.1`, bản kiểm định kỹ thuật cho class `DebiasedPLReranker`, và định hướng thực nghiệm mới theo chỉ đạo của giảng viên hướng dẫn (28/11/2026) để teammate kiểm định và triển khai.

---

## Phần 1 — Tóm Tắt Chỉ Đạo Của Thầy (28/11/2026) & Kiến Trúc Tổng Thể

Từ buổi báo cáo tiến độ ngày 28/11/2026, có **5 định hướng cốt lõi** cần bám sát:

1. **Bỏ qua các ca "quái đản" (*outliers*):** Những truy vấn khó đến mức mắt người nhìn còn không đoán được (nhóm `Unresolved@50` cực đoan) tạm xếp riêng làm *outlier*, không cố giải quyết ngay lúc này.
2. **Không ép một công thức cứng cho cả CIRR lẫn mọi nhóm của PinPoint — Bổ sung nhánh `Context Analysis`:**
   - Dùng LLM phân tích `(Ref, Query)` thành các ngữ cảnh (`add`, `remove`, `edit`, `context 1` [đổi domain nhưng giữ màu/texture], `context 2/3` [đổi hẳn domain & ngữ nghĩa, kiểu *recommendation*]) kèm **`confidence score`**.
   - **Cách làm 2 bước:** Trước mắt cho phép dùng **`if-else` cứng (gán cứng theo nhóm)** để đo trần xem từng nhóm cần gì; sau khi chốt xong thì **mềm hóa bằng trọng số (`confidence score`)** vào cùng một pipeline thống nhất (tuyệt đối không trình bày là *"if-else"* hay *"category classification"* khi viết báo cáo/paper).
3. **Tận dụng lại ý tưởng tốt của `v2 / v2.1`:** Không vứt bỏ hoàn toàn phiên bản cũ; giữ các ý tưởng mạnh (định tuyến mềm, phân rã phân cực/phủ định, `target_caption`, trích xuất 1-token logit) để chuyển hóa vào nhánh `Context Analysis` và tầng `Reranker`.
4. **Chốt trục Zero-Shot Stage-1 (`MMRet-MLLM-S1`) + Stage-2 (`Debiased Reranker`) & Đa backbone:**
   - Hoàn thiện toàn bộ cơ chế trên backbone mạnh nhất (`MMRet-MLLM-S1`, lưu ý: paper gốc *MegaPairs* xuất bản tại **ACL 2025**, `arXiv:2412.14475`).
   - Khi chốt bảng SOTA cuối cùng, cắm cùng cơ chế rerank lên **~3 backbone khác nhau** (`MMRet + ours`, `Backbone 2 + ours`, `Backbone 3 + ours`) và đối chứng chéo trên **PinPoint, CIRR, CIRCO**.
5. **Cách báo cáo kết quả PinPoint:** Không chỉ báo cáo 1 con số tổng chung của PinPoint trong giai đoạn phát triển. Cần **rã PinPoint theo từng phân nhóm (`add`, `remove`, `edit`, `context 1, 2, 3`)** để đánh giá rõ từng nhánh rồi mới tổng hợp lại.

### Sơ đồ kiến trúc tổng thể (khớp sơ đồ buổi họp 28/11)

```mermaid
flowchart TD
    IN["Input: Reference Image(s) I_r + Query t_m"] --> S1["Stage-1: MLLM Joint Encoder (MMRet-MLLM-S1 + 2-Image Canvas)"]
    DB["Image Database -> Encoder [E] -> Cached Gallery Vectors G"] --> S1
    S1 --> TOPK["Top-K Candidates (K = 30 hoặc 50) + Stage-1 Scores r"]

    IN --> CA["Nhánh Context Analysis (VLM 1 lần/query, có cache)\n• Phân phối ngữ cảnh mềm c_q (add/remove/edit/context 1,2,3)\n• Ràng buộc phân cực Φ(q) + src + jaccard(old,new) < 0.25\n• Trạng thái đích chuẩn hóa target_caption"]

    CA -. "Nếu context 2/3 (query ngắn, không cần Ref)\nBổ trợ kênh text γ_q·r_text(target_caption)" .-> TOPK

    TOPK --> WIN["Stage-2: Anchored Sliding Window (w=6, a=2)\n+ 2D Grid-Aware Derangement (xáo trộn cả Anchor)"]
    CA -->|"Nhúng Φ(q) & target_caption vào Prompt"| SCORER
    WIN --> SCORER["MLLM 1-Token Logit Scorer (Qwen2.5-VL-7B 4-bit)\nLưới 2×3 có nhãn [A]..[F] -> logits[:, -1] - bias b_k"]
    SCORER --> GATE{"m >= 2 & JSD <= τ_jsd?"}
    GATE -- "Chưa (m < M_max)" --> WIN
    GATE -- "Đạt / Hết M_max" --> MAP["Joint Convex Soft-BT MAP trên logit trung bình z̄\n(L-BFGS-B, < 1 ms CPU) -> s_BT"]
    MAP --> FUSE["Soft-Weighted Fusion theo c_q & JSD\ns_final = (1 - β_q)·s_BT + β_q·r - κ_q·I[x ∈ Refs]"]
    CA -->|"Trọng số mềm β_q(c_q), κ_q(c_q)"| FUSE
    FUSE --> OUT["Top-10 Reranked Output"]
```

---

## Phần 2 — Kiểm Định Code `DebiasedPLReranker` Hiện Tại Của Teammate

### 2.1. Những điểm làm RẤT TỐT (giữ nguyên ~80% khung code)
- **`make_derangement_schedule` (2D grid-aware):** Xét tối ưu từ điển giảm điểm bất động (*fixed points*) lẫn giảm trùng lặp cạnh kề ngang–dọc trên lưới 3 cột — rất sạch và đúng lý thuyết.
- **Lõi tối ưu & hiệu chuẩn:** `normalized_entropy`, `normalized_jsd`, `calibrate_tau_nll`, `fit_global_soft_luce`, `fit_global_soft_bt` đều cài `L-BFGS-B` kèm gradient giải tích (`jac=True`).
- **Hạ tầng kỹ thuật:** Cache nguyên tử `save_npz_atomic` lên Drive, tái sử dụng cache gallery `mmret_mllm_s1`, tương thích trực tiếp cả **PinPoint** và **CIRR** (`IS_CIRR`, `rerank_heldout_table`), và có sẵn self-test + deterministic dry-run không cần GPU.

### 2.2. Một lỗi kiến trúc CHÍ TỬ cần sửa NGAY trước khi chạy GPU

Trong `_score_permuted_window`, code hiện tại đang chạy:
```python
canvas = self._window_canvas(...)
e_win = self._encode([{"text": text, "image": canvas}], prompt=self.window_prompt)[0]
raw_cos = (self.G[ordered_cand_idxs] @ e_win).astype(np.float32)
```

Cách này **lệch bản chất thiết kế** và sẽ cho kết quả kém hoặc không kích hoạt early-exit, vì 3 lý do:
1. **Sai bản chất model:** `BAAI/BGE-VL-MLLM-S1` là **Bi-Encoder (Embedding Model)** huấn luyện trên `(1 ảnh gốc + text) → 1 vector`, không phải Generative/Instruction-Tuned MLLM để đọc contact-sheet 7–8 ảnh ghép trên `512×512` (mỗi ảnh ứng viên chỉ còn `~160×145 px`, không có nhãn `[A]..[F]`).
2. **Hiệu ứng pha loãng về Hard Negative (*Centroid Dilution*):** Bi-Encoder có xu hướng nén trung bình thị giác của cả khung hình. Nếu cửa sổ có 5 *Hard Negative* giống nhau và 1 ảnh *Positive* khác biệt, `e_win` sẽ bị kéo về cụm 5 *Hard Negative*, khiến `G @ e_win` chấm điểm cao nhất cho chính *Hard Negative*.
3. **Bẫy thang đo cosine làm `early_exit_rate ≈ 0%`:** Trong Top-30 của `BGE-VL-MLLM-S1`, chênh lệch cosine giữa 6 ứng viên thường chỉ `0.02–0.05`. Nhân `logit_scale = 25.0` chia `tau_cal = 1.5` chỉ tạo chênh lệch logit `~0.3–0.8` $\implies$ softmax gần đều (`h_norm ≈ 0.95 >> tau_ent = 0.62`) $\implies$ cổng dừng sớm gần như **không bao giờ thoát sớm**, luôn chạy full `m_max = 5` và fallback về Stage-1.

> **Cách sửa chuẩn:** Giữ `BAAI/BGE-VL-MLLM-S1` cho **Stage-1** (tái sử dụng cache `G` & `q_cache`), giải phóng VRAM (`unload()`), rồi nạp **`Qwen2.5-VL-7B-Instruct` 4-bit NF4** (~5.5 GB VRAM) làm **Stage-2 Scorer**: vẽ nhãn đỏ `[A]..[F]` lên lưới `2×3` (khống chế `max_pixels` an toàn cho T4 15GB) và chạy **1 forward pass** đọc `logits[:, -1, token_ids("A".."F")]`.

### 2.3. Bốn điểm cần vá thêm vào `DebiasedPLReranker`

| # | Vấn đề trong code hiện tại | Bản vá đề xuất |
| :--- | :--- | :--- |
| **1. Bẫy đa đáp án (*Multi-Positive Entropy Trap*)** | Gating dùng `h_norm <= tau_ent and jsd_norm <= tau_jsd`; giảm `gamma_b` theo `h_final`; tính `u_q = mean(window_entropies)`. Trên PinPoint (~9 ảnh đúng/query) & CIRCO (~4.2 ảnh đúng), cửa sổ 1 chứa 3–4 ảnh đúng cùng lúc $\implies$ `h_final` cao dù MLLM không nhiễu $\implies$ phạt oan cửa sổ tốt nhất. | Chuyển Early-Exit, trọng số $\gamma_b$, và độ bất định fallback `u_q` sang dùng **$\widehat{\text{JSD}}$** (độ lệch giữa các hoán vị) làm tiêu chí chính. |
| **2. Cầu nối thang điểm & Công thức MAP** | Mặc định `a = 1` (dễ gãy cầu nối giữa cửa sổ) và `mle_mode = "soft_luce"` trên trung bình số học xác suất `p_bar`. | Đổi mặc định sang **`a = 2`** (hoặc thêm 1 cửa sổ *Finals*). Lưu **logit trung bình đã hiệu chuẩn $\bar{z}$** (có trừ bias chữ cái $b_k$ đo bằng ảnh trắng/content-free) và giải **`Soft-BT`** trực tiếp bằng $\sigma(\bar{z}_i - \bar{z}_j)$ để phân giải tốt hạng 2–6 cho `mAP@10`. |
| **3. Cache Ablation & Lỗi `None`** | Khi early-exit thì dừng không lưu các hoán vị sau; `rerank_tune_mask` gọi `sorted(p)` dễ lỗi `TypeError` nếu `positive_candidates` chứa `None`. | Thêm cờ `cache_all_perms = True` lưu đủ raw logits cho cả $M_{\max}=5$ hoán vị (chỉ tốn GPU 1 lần, toàn bộ ablation `A0–A6` chạy trên CPU trong 5 phút). Lọc `[x for x in p if x]` trong `rerank_tune_mask`. |
| **4. Đặc thù CIR & Móc nối `Context Analysis`** | Chưa có `CopyPen` cho `x in Refs(q)` và chưa nhận ngữ cảnh phân cực $\Phi(q)$ + `target_caption`. | Thêm `- kappa_q * I[x in Refs(q)]` vào `s_final` và cho phép truyền thêm `context_str` ($\Phi(q)$ + `target_caption`) vào prompt Stage-2. |

---

## Phần 3 — 4 Ý Tưởng Gốc Từ `LM-CIR v2 / v2.1` Nên Trích Xuất & Chuyển Hóa

### Bảng phân loại nhanh các thành phần của `v2 / v2.1`

| Trạng thái | Thành phần từ `v2 / v2.1` | Lý do chốt |
| :--- | :--- | :--- |
| **GIỮ & CHUYỂN HÓA (4)** | (1) Định tuyến mềm `p_edit`; (2) Phân rã phân cực + `src` + `jaccard < 0.25`; (3) Trích xuất 1-token Logit; (4) `target_caption` | Đã chứng minh hiệu quả thực nghiệm trên PinPoint/CIRR và khớp trực tiếp với cơ chế 2026 + sơ đồ 28/11 của thầy. |
| **THỬ CÓ ĐIỀU KIỆN (1)** | Phạt negative bằng vector hiệu `norm(t_old - t_new)` (Bước ④ `v2.1`) | Ở `v2.1` bị vô hiệu hóa ($\gamma = 1.0$) và làm tụt CIRR. Chỉ thử như tín hiệu phụ trong Top-30 cho riêng phân nhóm `remove`; không giúp hơn Listwise VLM thì bỏ. |
| **BỎ HẲN (4)** | Kênh B (`chB` caption-to-caption); Parser voting `K=3`; Stage-1 `CLIP` + `chA` cộng ảnh gốc; Pointwise Critic `Yes/No` | Đã có bằng chứng thực nghiệm bác bỏ (`chB` làm tụt điểm, `K=3` làm rụng `preserve`, `CLIP` khóa trần `R@20 = 0.374`, Pointwise gây `Harmed` 24–30%). |

---

### Chi tiết 4 ý tưởng giữ lại (Ý tưởng gốc $\rightarrow$ Cơ sở toán học $\rightarrow$ Cơ sở áp dụng $\rightarrow$ Cách chuyển hóa)

#### 1. Định tuyến mềm theo ngữ cảnh (`p_edit` $\longrightarrow$ `Context Analysis + Soft Weighting`)
- **Ý tưởng gốc (`v2.1`):** Parser dự đoán `task ∈ {edit, context}` và `p_edit ∈ [0, 1]` để tự điều chỉnh mức độ phụ thuộc vào ảnh tham chiếu $I_r$.
- **Cơ sở toán học:**
  - *Cũ (`v2.1` chA):*
    $$s_A(x) = z\!\big(\cos(e_t(\hat{t}), e_v(x))\big) + \alpha_{\max} \cdot p_{\text{edit}} \cdot \sum_{k} w_k \, z\!\big(\cos(e_v(I_k), e_v(x))\big)$$
  - *Mới:* Mở rộng $p_{\text{edit}}$ thành **vector phân phối ngữ cảnh mềm** $\mathbf{c}_q = (c_{q,1}, \dots, c_{q,C}) \in \Delta^{C-1}$ trên các nhóm (`edit`, `add`, `remove`, `context_1_transfer`, `context_2_broad`, `multi_image`). Mềm hóa toàn bộ nhánh rẽ thành tổ hợp trơn:
    $$s_{\text{final}}(x) = (1 - \beta_q)\,\tilde{s}^{\text{BT}}(x) + \beta_q\,\tilde{r}_{\text{S1}}(x) - \kappa_q \cdot \mathbb{I}[x \in \text{Refs}(q)]$$
    $$\beta_q = \operatorname{clip}\!\big(\beta_0 + \mathbf{w}_\beta^\top \mathbf{c}_q + \eta\,\overline{\text{JSD}}_q,\; 0,\; \beta_{\max}\big), \qquad \kappa_q = \mathbf{w}_\kappa^\top \mathbf{c}_q$$
- **Cơ sở áp dụng:** Giải quyết xung đột giữa CIRR (cần giữ sát `Ref`), PinPoint `Negation` (`78.4%` ref là hard negative), và `Context 2/3` (bỏ hẳn `Ref`); đáp ứng trực tiếp chỉ đạo mềm hóa `if-else` của thầy.
- **Cách chuyển hóa:** Pha 1 dùng $\mathbf{c}_q$ one-hot (`if-else` cứng) để đo trần từng phân nhóm; Pha 2 thay bằng xác suất mềm từ `Context Analysis` thành một pipeline duy nhất.

---

#### 2. Phân rã ràng buộc có phân cực (`add / remove / modify / preserve`) + Gán nguồn `src` + Lọc `jaccard < 0.25`
- **Ý tưởng gốc (`v2.1`):** Tách câu lệnh thành hai tập ràng buộc đối cực ($\mathcal{P}$: phải có/giữ; $\mathcal{N}$: cấm xuất hiện), gắn thẻ nguồn `src ∈ {1, 2, text}` cho câu 2 ảnh, và loại lỗi `old` nằm trong `new` bằng `jaccard(old, new) < 0.25`.
- **Cơ sở toán học:**
  - *Làm sạch ràng buộc cấm:*
    $$\mathcal{N}_{\text{clean}} = \mathcal{N}_{\text{remove}} \cup \left\{\text{old} \in \mathcal{M} \;\middle|\; J(\text{old}, \text{new}) = \frac{|\text{tok}(\text{old}) \cap \text{tok}(\text{new})|}{|\text{tok}(\text{old}) \cup \text{tok}(\text{new})|} < 0.25\right\}$$
  - *Điều kiện hóa Listwise Scorer:* Đóng gói thành ngữ cảnh có cấu trúc $\Phi(q) = (\mathcal{P}_{\text{src}}, \mathcal{N}_{\text{clean}})$ đưa trực tiếp vào phân phối chọn ứng viên đồng thời trên cửa sổ $W_b$:
    $$p_i^{(b,m)} = P_{\text{MLLM}}\!\big(\text{ID}_i \;\big|\; I_{\text{ref}},\, t_m,\, \Phi(q),\, \pi_m(W_b)\big)$$
- **Cơ sở áp dụng:** Parser `v2.1` cực ổn định (`<1%` fallback trên CIRR) và là yếu tố kéo `NegRecall@10` xuống `0.1984` (vượt `MMRet` `0.2186`) và tăng `Context Fit (+0.0388)`, `Complement (+0.0524)` nhờ lọc *Target-Domain Hard Negatives*. Đặc biệt, vì **1-token Logit Listwise không có Chain-of-Thought** trong từng cửa sổ, việc tính $\Phi(q)$ **1 lần/query** giúp đẩy bước suy luận ra ngoài vòng lặp 14–18 lượt gọi MLLM.
- **Cách chuyển hóa:** Gộp vào chung 1 lần gọi `Context Analysis`, xuất 3 dòng ngắn (`MUST_HAVE`, `MUST_KEEP`, `MUST_NOT_HAVE` gắn `[Img1]/[Img2]`) nhúng vào prompt Reranker. Kiểm chứng bằng ablation: `Raw Instruction` vs. `Raw Instruction + Φ(q)`.

---

#### 3. Trích xuất 1-token Logit trực tiếp (`log P(token)`) — Nâng từ Pointwise sang Debiased Listwise
- **Ý tưởng gốc (`v2.1`):** Block 5 của `v2.1` chạy 1 forward pass lấy trực tiếp `log P("Yes"/"No")` thay vì sinh text tự do chậm chạp.
- **Cơ sở toán học:** Nâng từ 2 token nhị phân độc lập (Pointwise, thiếu mẫu số chuẩn hóa chung) lên **6 token nhãn ứng viên $\mathcal{L} = \{\text{A}, \dots, \text{F}\}$** qua $m \in [2, 5]$ hoán vị *Derangement* $\pi_m$ (xáo trộn cả *Anchor*):
  1. **Khử bias chữ cái (0-shot) & Hiệu chuẩn nhiệt độ:**
     $$\tilde{z}_i^{(b,m)} = \frac{z_{\pi_m(i)}^{(b,m)} - b_{\pi_m(i)}}{\tau_{\text{cal}}}, \qquad p_i^{(b,m)} = \frac{\exp(\tilde{z}_i^{(b,m)})}{\sum_{j \in W_b} \exp(\tilde{z}_j^{(b,m)})}$$
     *(trong đó $b_k$ đo bằng ảnh trắng/content-free; $\tau_{\text{cal}}$ fit 1 lần trên tập val rồi đóng băng).*
  2. **Early-Exit theo $\widehat{\text{JSD}}$ (vá bẫy multi-positive):**
     $$\widehat{\text{JSD}}^{(b,m)} = H\!\left(\frac{1}{m}\sum_{t=1}^m p^{(b,t)}\right) - \frac{1}{m}\sum_{t=1}^m H\!\big(p^{(b,t)}\big) \le \tau_{\text{jsd}} \quad (m \ge 2)$$
  3. **Joint Convex Soft-BT MAP trên logit trung bình $\bar{z}_i^{(b)} = \frac{1}{m}\sum_{t=1}^m \tilde{z}_i^{(b,t)}$:**
     $$\min_{\mathbf{s} \in \mathbb{R}^{K}} \; -\sum_{b=1}^{B} \gamma_b \sum_{\substack{i,j \in W_b \\ i \neq j}} \sigma\!\big(\bar{z}_i^{(b)} - \bar{z}_j^{(b)}\big)\log \sigma(s_i - s_j) + \frac{\lambda}{2}\|\mathbf{s}\|_2^2$$
- **Cơ sở áp dụng:** Khớp SOTA 2026 (*"Multimodal Reranking Is a System One Decision"*, *FreeRet* ICML 2026), nhanh hơn ~5–10× bản decode JSON 96-token, và nâng tầm đóng góp từ `Level 1` (ghép pipeline) lên **`Level 3` (cơ chế suy luận xác suất có nền toán học rõ ràng, model-agnostic)**.
- **Cách chuyển hóa:** Dùng lại kỹ thuật lấy `logits[:, -1, token_ids]` đã chạy ổn định ở `v2.1` (Cell 44), đổi sang `["A".."F"]` trên lưới `2×3` của `Qwen2.5-VL-7B-Instruct` 4-bit.

---

#### 4. `target_caption` (Mô tả trạng thái đích chuẩn hóa)
- **Ý tưởng gốc (`v2.1`):** Viết lại 1 câu mô tả hoàn chỉnh về trạng thái ảnh đích mong muốn thay vì câu lệnh kiểu chỉnh sửa (*delta*).
- **Cơ sở toán học:**
  - *Chuẩn hóa paraphrase:* Giảm phương sai giữa 6 biến thể ngôn ngữ của cùng ý định:
    $$\operatorname{Var}_{r \in \{1..6\}}\!\big[e(\hat{t}^{*(r)})\big] \ll \operatorname{Var}_{r \in \{1..6\}}\!\big[e(t_m^{(r)})\big]$$
  - *Kênh bổ trợ có điều kiện cho `context 2/3` (query quá ngắn, không cần `Ref`):*
    $$r_{\text{S1}}^+(x) = (1 - \gamma_q)\, \tilde{r}_{\text{MMRet}}(I_r, t_m; x) + \gamma_q\, \tilde{r}_{\text{text}}(\hat{t}^*; x)$$
    với $\gamma_q \approx 0$ trên `CIRR`/`Swap` và $\gamma_q > 0$ chỉ khi `Context Analysis` báo `context 2/3`.
- **Cơ sở áp dụng:** Khôi phục `target_caption` ở `v2.1` kéo `mAP@10` từ `0.1442 → 0.2403` và đạt `ling_sens_range = 0.222` (ổn định hơn `MMRet` `0.228`). Khớp trực tiếp *ASAP-CIR* (2026) và gợi ý phút 11:20–13:05 của thầy.
- **Cách chuyển hóa:** (a) Đưa 1 câu `target_caption` vào prompt Stage-2 Reranker (toàn cục, an toàn 100%); (b) Chỉ cộng thêm kênh text $\gamma_q$ ở Stage-1 cho nhóm `context 2/3`.

---

## Phần 4 — Checklist Triển Khai & Kiểm Định Thực Nghiệm (3 Luồng Song Song)

### Luồng 1 — Module `Context Analysis` (Độc lập + Unit Test)
- [ ] Chốt định nghĩa 5–6 ngữ cảnh (`add`, `remove`, `edit`, `context_1_transfer`, `context_2_broad`, `multi_image`).
- [ ] Cài prompt 1 lượt (`Qwen2.5-VL-7B` 4-bit, `K=1`) xuất JSON gồm: `context_probs` ($\mathbf{c}_q$), `target_caption`, `must_have / must_keep / must_not_have` (có `src` và lọc `jaccard(old,new) < 0.25`).
- [ ] Chạy unit test độc lập trên mẫu từng nhóm PinPoint + CIRR để kiểm tra độ chính xác phân loại và độ ổn định JSON.

### Luồng 2 — Vá & Chạy `DebiasedPLReranker`
- [ ] **CPU Synthetic Simulation (~15 phút):** Kiểm chứng `JSD`-only gating (kịch bản 3–4 ảnh đúng ở cửa sổ 1) và `Soft-BT` trên $\bar{z}$ vs. `Soft-Luce` trên `p_bar`.
- [ ] **Đổi Scorer trong `_score_permuted_window`:** Thay `BGE-VL-MLLM-S1` contact-sheet bằng **`Qwen2.5-VL-7B-Instruct` 4-bit** vẽ nhãn `[A]..[F]` trên lưới `2×3` + đọc 1-token logits `A..F` + trừ bias chữ cái $b_k$ (nhớ `unload()` Stage-1 trước khi nạp Stage-2).
- [ ] **Áp dụng 4 bản vá:** `JSD` gating/weighting, `a = 2`, `Soft-BT` trên $\bar{z}$, `CopyPen`, lọc `None` ở `rerank_tune_mask`, và bật `cache_all_perms = True`.
- [ ] **Smoke test 5 câu** trên Colab T4/L4 (kiểm tra VRAM, `early_exit_rate`, tốc độ/query) $\rightarrow$ **Chạy Full 272q PinPoint** lưu raw logits cả 5 hoán vị.

### Luồng 3 — Đánh Giá Rã Nhóm & Đối Chứng Tổng Quát (Đúng Yêu Cầu Thầy)
- [ ] **Bảng Ablation trên CPU (từ raw logits đã cache, 0 giây GPU):** `A0–A6` (`Cyclic vs Derangement`, `Raw vs Calibrated + b_k`, `H vs JSD`, `Soft-Luce vs Soft-BT`, `Fallback`, `CopyPen`) + **`Raw Instruction` vs. `Raw Instruction + Φ(q) + target_caption`**.
- [ ] **Báo cáo rã nhóm PinPoint (`HELD-OUT`, kèm `95% Cluster Bootstrap CI`):** Tách riêng kết quả từng nhóm `add`, `remove`, `edit`, `context 1`, `context 2/3`, `multi_image` (so sánh `if-else` cứng đo trần vs. `Soft Weighting` theo $\mathbf{c}_q$).
- [ ] **Đối chứng tổng quát (đóng băng siêu tham số, không tune lại):**
  - Chéo **Benchmark:** `CIRR` (`500q` / `full val`) và `CIRCO val`.
  - Chéo **Backbone (~3 backbone):** `MMRet-MLLM-S1 + ours`, `MMRet-CLIP + ours`, và 1 backbone thứ 3 (VD: `MetaCLIP2` hoặc `Qwen3-VL-Embedding`).
