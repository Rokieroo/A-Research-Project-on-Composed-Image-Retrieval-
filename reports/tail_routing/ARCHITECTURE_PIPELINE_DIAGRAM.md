# Kiến Trúc Tổng Thể Pipeline & Cơ Chế Tail Routing (SC203 PinPoint)

Tài liệu này chuyển hóa bản vẽ tay cuộc họp thành sơ đồ chuẩn cho báo cáo/slide, khớp với vector SVG tại [ARCHITECTURE_PIPELINE_DIAGRAM.svg](ARCHITECTURE_PIPELINE_DIAGRAM.svg).

---

## 1. Sơ Đồ Kiến Trúc (Mermaid)

```mermaid
flowchart LR
    IN["Input: Ref Img(s) + Query t_q"] --> S1["Stage 1: MMRet-MLLM-S1 + 2-Img Decomp\nHELD: 0.3001 -> 0.312 | Top-30 Oracle: 0.5474"]
    DB["Gallery DB (7,424)\nEncoder [E] -> Cached G"] --> S1

    IN --> S0["Stage 0: Qwen2.5-VL-7B (1-Token Logit Head A..E)\nc_q = softmax((z_q - b)/tau), H(c_q), modified_query"]

    S1 -->|"Top-30 Candidates"| S2["Stage 2: Anchored Sliding Window (w=6/5, a=1)\n+ Cyclic Derangements + JSD Gate + Qwen7B Soft-BT\nV3.4: 0.3853 | V4.2: 0.3853"]
    S0 -->|"modified_query + Phi(q)"| S2

    S1 -->|"prior scores r_S1"| TAIL["Tail Fusion & Copy/Neg Filter\nw_q = lam*w_cat + (1-lam)*w_glob\nHard if-else: 0.3521 (overfit)\nSmooth S1c: 0.3893 | S6 Prior: 0.3883"]
    S2 -->|"rerank scores s_S2"| TAIL
    S0 -->|"soft probs c_q & H(c_q)"| TAIL

    TAIL --> OUT["Top-10 Output -> Per-Category Eval\nSwap (0.4931) · Context Fit (0.4388)\nComplement (0.4395) · Composition (0.0961)"]
```

---

## 2. Công Thức Toán Học Của 4 Tầng

1. **Stage 0 — 1-Token VLM Context & Confidence Head (thay cho phân loại JSON cứng):**
   - Thay vì yêu cầu LLM viết chuỗi `"edit"` hoặc đoán float `"0.0"`/`"1.0"` bằng chữ, trích xuất 1-step next-token logits trên `["A","B","C","D","E"]` (`Edit/Swap`, `Add`, `Remove`, `Context Transfer`, `Complement`):
     $$\mathbf{c}_q = \operatorname{softmax}\!\left(\frac{\mathbf{z}_q - \mathbf{b}}{\tau_{\text{cls}}}\right) \in \Delta^4, \qquad H(\mathbf{c}_q) = -\frac{\sum_k c_{q,k}\log c_{q,k}}{\log 5}$$
2. **Stage 1 — Adaptive Joint Retrieval (`MMRet-MLLM-S1` + `2-Img Decomp`):**
   - Lọc top-$K$ ($K=30$) ứng viên từ `7,424` ảnh gallery.
3. **Stage 2 — Permutation-Debiased Listwise Reranker (`Qwen2.5-VL-7B` Soft-BT):**
   - Cửa sổ trượt neo ($w=6$ cho 1-ảnh, $w=5$ cho 2-ảnh, $a=1$) kết hợp hoán vị Cyclic Derangements, cổng dừng sớm JSD, và tối ưu Soft Bradley-Terry toàn cục.
4. **Tail — Confidence-Regularized Shrinkage Fusion (thay `if-else` cứng):**
   - *Empirical-Bayes Shrinkage (tránh overfit lát cắt nhỏ):*
     $$\lambda_c = \frac{n_{\text{tune}}(c)}{n_{\text{tune}}(c) + \tau}, \qquad \mathbf{w}_q = \lambda_c \mathbf{w}_c + (1 - \lambda_c)\mathbf{w}_{\text{global}}$$
   - Với `S1c` ($\tau \to \infty$): $\mathbf{w}_{\text{global}} = (0.75\, \text{V3.4},\; 0.25\, \text{V4.2},\; 0.0\, \text{S1})$ đạt **`HELD = 0.3893`**, **`ALL = 0.3314`**.
