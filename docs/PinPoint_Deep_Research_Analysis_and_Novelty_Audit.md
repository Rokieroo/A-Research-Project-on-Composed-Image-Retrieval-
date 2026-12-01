# Báo Cáo Phân Tích Học Thuật Chuyên Sâu: Cơ Chế Hard Negative trên PinPoint, So Sánh Tiến Hóa Pipeline (`v2.0 → Nhánh A`), Hướng Nâng Cấp Tổng Quát & Kiểm Toán Tính Mới

**Ngày tổng hợp:** 2026-11-27  
**Chế độ nghiên cứu:** `academic-deep-research` (kết hợp *Quick Research Brief*, *Academic Fact-Check & Methodological Review*, và *Academic Novelty Audit*)  
**Tài liệu & dữ liệu nội bộ tham chiếu:**
- *Báo cáo Phân tích Chuyên sâu Bộ dữ liệu PinPoint* (`PinPoint_Query_Taxonomy_Report.md`, phân tích 7.635 truy vấn)
- *Báo cáo Tổng kết & Lưu trữ Ký ức Dự án LM-CIR* (`LM_CIR_Project_Memory_Report.md`)
- *Báo cáo Đánh giá hướng đi hậu LM-CIR v2 cho bài toán Zero-Shot CIR* (`Academic_Deep_Research_CIR_2026_Report.md`)
- *Log kết quả thực nghiệm trực tiếp trên tập con 272 truy vấn / 7.424 ảnh gallery PinPoint* (thư mục dữ liệu nội bộ `PinPoint_MultiModel`)

---

## Tóm Tắt Nhanh (Executive TL;DR)

1. **Nghịch lý Hard Negative ở Cross-Domain (LM-CIR v2.0 / v2.1):** PinPoint thực chất có **64,75% cùng domain** (`G1 + G2`) và chỉ **13,15% khác domain** (`G3`). Trong `v2.0/v2.1`, bước phạt vector ở Stage 1 (`rrf_neg`) không tăng `mAP@10`; toàn bộ mức tăng ở `Context Fit (+0.0388)` và `Complement (+0.0524)` đến từ **Critic VLM Checklist ở Stage 2**, vì phần lớn Hard Negative của nhóm khác miền nằm sẵn trong **domain đích** (đúng vật thể nhưng sai màu sắc/họa tiết chuyển giao từ ảnh gốc).
2. **Ý tưởng "Query loang domain $\rightarrow$ Ảnh chọn lọc tinh":** Hoàn toàn khả thi về mặt lý thuyết (*LDRE*, *WISER*, *FreeRet*), nhưng dễ vướng 3 rủi ro lớn (*Precision Dilution*, xung đột bản chất giữa `G3` và `G4`, và rò rỉ kiểm định) cùng nguy cơ mất tính tổng quát nếu gắn thêm các luật `if-else` thủ công như `CIELAB / Gram Style`. Do đó nhóm quyết định **dừng hướng này**.
3. **Bốn hướng nâng cấp tổng quát 100% (Benchmark-Agnostic SOTA 2025–2026):** (1) *System-One Logit Listwise + Permutation-Debiased Tournament*, (2) *Funnel Cascade 3 tầng (`Top-50 → Top-16 → Top-6`)*, (3) *Target-State Reconstruction (`ASAP-CIR`)*, và (4) *Nâng cấp Backbone (`Qwen3-VL-Embedding`) hoặc Học biểu diễn nhẹ trên 1 GPU (`FlowCIR` / `FactEmbed` / `ReCALL`)*.
4. **Kiểm định bản chất & Tính mới:** Phát biểu *"từ v1 đến Nhánh A, B vẫn là ghép module thành pipeline"* **đúng ~85%**. Nhánh A hiện tại đạt **`Level 1` về phương pháp** (clean integration) nhưng mạnh ở **`Level 2` về bằng chứng thực nghiệm & chẩn đoán** (`HELD mAP@10 = 0.3115–0.3120`, `95% CI > 0`, hạ `Harmed` xuống 6%). Muốn đạt **`Level 3` (tính mới thuật toán thật)**, cần đầu tư sâu vào **mô hình toán học xếp hạng khử thiên kiến (`Bradley-Terry Logit Listwise + Entropy Gating`)** hoặc chuyển sang **học biểu diễn nhẹ trên 1 GPU**.

---

## Phần 1 — Vì sao `LM-CIR v2.0 / v2.1` né *Hard Negative* lại tăng mạnh trên PinPoint, kể cả ở nhóm *Cross-Domain*?

### 1.1. Kiểm toán tiền đề (*Premise Audit*)

Kiểm toán trực tiếp trên **7.635 truy vấn PinPoint** và log chạy thật của **LM-CIR v2.0 (`8218bc`) / v2.1 (`2165f4`)** trên 272 truy vấn cho thấy hai sự thật quan trọng:

1. **PinPoint không phải "hầu như cross-domain":** Theo phân loại định tính `G1–G8` trong *Báo cáo Phân tích Chuyên sâu Bộ dữ liệu PinPoint* (`PinPoint_Query_Taxonomy_Report.md`), **64,75%** (4.944/7.635 câu) là **Modify cùng domain (`M1 = G1 + G2`)**, chỉ **13,15%** (1.004 câu) là **Modify khác domain (`G3`)** và **10,37%** là **Query rộng (`G4–G6`)**. Ngay trên tập con 272 truy vấn (dù bị lấy mẫu dư `G3`), nhóm `M1` vẫn chiếm hơn một nửa, và trong nhãn `Context Fit` có tới **47,3%** câu chỉ đổi phong cách trên *cùng* đối tượng gốc.
2. **Bước phạt negative ở Stage 1 (`rrf → rrf_neg`) KHÔNG làm tăng `mAP@10`; 100% mức tăng đến từ Critic VLM Checklist ở Stage 2 (`final`):**

| Nhóm nhãn chính thức (272q) | `v2.0 rrf → rrf_neg → final` | `v2.1 rrf → rrf_neg → final` | $\Delta$ `v2.1` (`final − rrf`) | `v2.1 NegR@10` (`rrf → final`) | `v2.1 ref@1` (`rrf → final`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Toàn tập (272q)** | `0.1214 → 0.1214 → 0.1454` | `0.2137 → 0.2137 → 0.2380` | **`+0.0243`** | `0.2372 → 0.1989` | `0.0882 → 0.1176` |
| **`Complement` (`n = 6`, khác domain)** | `0.2387 → 0.2387 → 0.3197` | `0.3521 → 0.3521 → 0.4045` | **`+0.0524`** | **`0.250 → 0.133`** | `0.00 → 0.00` |
| **`Context Fit` (`n = 102`, giàu `G3`)** | `0.0820 → 0.0820 → 0.1114` | `0.2494 → 0.2494 → 0.2882` | **`+0.0388`** | **`0.189 → 0.150`** | `0.09 → 0.10` |
| **`Swap` (`n = 105`, cùng domain)** | `0.2013 → 0.2013 → 0.2210` | `0.2742 → 0.2742 → 0.2913` | `+0.0171` | `0.271 → 0.212` | `0.11 → 0.14` |
| **`Composition` (`n = 49`, 2 ảnh)** | `0.0161 → 0.0161 → 0.0280` | `0.0162 → 0.0162 → 0.0290` | `+0.0129` | `0.208 → 0.220` | `0.06 → 0.14` |

`Context Fit` (**`+0.0388`**) và `Complement` (**`+0.0524`**) tăng gấp **2–3 lần** `Swap` (`+0.0171`), dù tỷ lệ copy ảnh gốc `ref@1` không hề giảm (`0.0882 → 0.1176`).

### 1.2. Cơ chế *Double-Trap Hard Negatives* trong Cross-Domain

1. **Bẫy 1 — *Source-Domain Copy Trap*:** Vẫn có **34,86%** câu `G3 Cross-Domain` và **31,48%** câu `G5 Complement` đặt chính ảnh gốc `Ref1` vào tập Hard Negative. Khi trộn vector ảnh gốc ở kênh `chA` (`NegR@10 = 0.2859`, `ref@1 = 20.22%`), ảnh miền gốc tràn vào Top-10.
2. **Bẫy 2 — *Target-Domain Attribute-Mismatch Trap* (nguyên nhân chính):** Số Hard Negative sạch trung bình ở nhóm khác miền còn **cao hơn cả nhóm cùng miền** (`G3 = 35,72`, `G5 = 38,15` so với `G1 = 29,32`). Phần lớn các Hard Negative này **nằm sẵn ngay trong domain đích**: khớp 100% danh mục vật thể đích (đánh lừa hoàn toàn đường tắt văn bản của CLIP Stage 1; Attimonelli et al., 2026), nhưng **sai bảng màu / họa tiết / chất liệu chuyển giao từ ảnh gốc**.
3. **Vai trò của Critic VLM (v2.0/v2.1) và FreeRet Listwise (Nhánh A):** Khi VLM nhìn song song ảnh ứng viên + ảnh gốc `Ref1` để kiểm tra từng tiêu chí chuyển giao, nó đẩy chính nhóm *Target-Domain Hard Negatives* này xuống cuối Top-20, giúp ảnh Positive trồi lên Top-10 (ở Nhánh A, `cross_domain_transfer` đạt `21 Helped / chỉ 4 Harmed`, `+0.0112`).

---

## Phần 2 — Phân Tích Ý Tưởng "Query Loang Domain Khả Dĩ $\rightarrow$ Ảnh Chọn Lọc Tinh", So Sánh Pipeline & Lý Do Dừng Hướng Này

### 2.1. Nền tảng học thuật (2024–2026)

| Công trình | Hội nghị / Năm | Hạng nguồn | Cơ chế liên quan |
| :--- | :---: | :---: | :--- |
| **CIReVL** (Karthik et al., 2024) | ICLR 2024 | **Grade A** | Tách suy luận sang miền ngôn ngữ (*Vision-by-Language*) trước khi tìm ảnh. |
| **LDRE** (Yang et al., 2024a) | SIGIR 2024 *(Best Paper HM)* | **Grade A** | *LLM-based Divergent Reasoning and Ensemble*: sinh nhiều giả thuyết diễn giải phân kỳ phủ các miền/biến thể đích khả dĩ. |
| **SEIZE** (Yang et al., 2024b) | ACM MM 2024 | **Grade A** | *Breadth Compositional Reasoning* + đo *Semantic Editing Increment*. |
| **CCIN** (CVPR 2025) | CVPR 2025 | **Grade A** | *Compositional Conflict Identification and Neutralization*: nhận diện và trung hòa xung đột thuộc tính trước khi truy hồi. |
| **IP-CIR** & **CIG** (Wang et al., 2025) | CVPR 2025 | **Grade A** | Tạo *Imagined Proxy* ở domain đích bằng ngôn ngữ/ảnh sinh để bắc cầu khác miền. |
| **WISER** (Wang, Qu et al., 2026) | CVPR 2026 | **Grade A** | *Wider Search* (đa nhánh song song T2I + I2I) $\rightarrow$ *Adaptive Fusion* $\rightarrow$ *Deeper Thinking*. |
| **FreeRet** (Zhu et al., 2026) | ICML 2026 | **Grade A** | Dùng MLLM so sánh song song nhiều ứng viên dưới khung trắc nghiệm trung tính `[A]–[D]` với ảnh gốc. |
| **FactEmbed** (Moon et al., 2026) & **DRC** (2025–2026) | arXiv 2025–2026 | **Grade B** | Phân rã biểu diễn thành các trục tách biệt (*style / color / content*). |

### 2.2. Đối chiếu Pipeline gốc (`LM-CIR v2.0 / v2.1`) với Pipeline Mới (`Nhánh A` & `Nhánh A+ Fan-Out`)

#### Trích lại kiến trúc `LM-CIR v2.0` (`8218bc`) và `v2.1` (`2165f4`)
*(Tổng hợp từ Mục 5 trong Báo cáo Tổng kết Dự án LM-CIR — `LM_CIR_Project_Memory_Report.md`)*

- **`LM-CIR v2.0` (`8218bc`, `mAP@10 = 0.1454`):** Parser `Qwen2.5-VL-7B` 4-bit (`K = 3`, `temp = 0.7`, vote đa số `Jaccard ≥ 0.5`, không có `target_caption`); 4 kênh Stage 1 trên `CLIP ViT-L/14` (`chA`, `chB text→text` bật gây nhiễu, `chC`, `chD`); `RRF (k=60)` $\rightarrow$ Bước ④ phạt negative mềm chỉ cho `remove` $\rightarrow$ Critic VLM 7B Pointwise Yes/No Top-20.
- **Sơ đồ `LM-CIR v2.1` (`2165f4`, `mAP@10 = 0.2380`, `NegR@10 = 0.1989`):**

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

#### Sơ đồ Pipeline Mới (`Nhánh A` hiện tại + nhánh thử nghiệm lý thuyết `Nhánh A+ Fan-Out`)

```mermaid
flowchart TD
    IN["Input: Ảnh tham chiếu I_r (1–2) + Câu lệnh T"] --> CL["Pha 1: VLM Query-Type Checklist\n(Qwen2.5-VL-7B 4-bit, 1 lượt)\nPhân loại 5 nhóm + must_have / must_keep / must_not_have"]

    IN --> S1M["Stage-1 Nền: MMRet-MLLM-S1 + 2-Image Canvas\n(Joint Encoder 1 lượt → Shortlist Top-20/50)\nHELD Baseline = 0.3028 | Oracle20 = 0.4739"]

    CL --> ROUTE{"Adaptive Routing\ntheo query_type"}

    ROUTE -->|"G1 Same-Domain / G2 Negation / Multi-Image"| S1M
    ROUTE -->|"G3 Cross-Domain / G4-G5 Broad (Mở rộng)"| FAN["Stage-1b: Query-Driven Domain Fan-Out (LDRE)\nSinh M=3 giả thuyết domain đích (h1, h2, h3)\nMax-Pool Text→Image trên MMRet-MLLM-S1 → Top-50"]

    S1M --> MERGE["Hợp nhất Shortlist\n(Bảo toàn Stage-1 + Bổ sung Fan-Out Top-20)"]
    FAN --> DIS{"Tầng lọc ảnh tách biệt vật thể\n(Object-Agnostic, 0 giây VLM)"}

    DIS -->|"G3: Chuyển màu / họa tiết"| LAB["CIELAB Palette EMD + Gram/DINOv2 Style\n(Chọn theo màu/chất liệu, mù danh mục vật thể)"]
    DIS -->|"G4/G5: Bối cảnh mở"| MERGE
    LAB --> MERGE

    MERGE --> LW["Pha 2: FreeRet Visual-Grid Listwise Reranker\nGhép lưới 2x2 có nhãn [A][B][C][D] + Ảnh gốc + Checklist\nCửa sổ trượt bubble-up (W=4, S=2) so sánh trực diện 4 ảnh"]

    LW --> FUSE["Pha 3: TUNE-Calibrated Fusion + CopyPen\nRRF / Pure Listwise − κ_ref · 1[x ∈ Refs(q)]\nHELD = 0.3115–0.3120 | NegR@10 = 0.2047 | Helped/Harmed = 45/9"]
```

#### Bảng đối chiếu 6 trục khác biệt

| Trục kiến trúc | `LM-CIR v2.0` (`8218bc`) | `LM-CIR v2.1` (`2165f4`) | `Nhánh A` (đã chạy trên Colab) | `Nhánh A+` (đề xuất lý thuyết Fan-Out) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Backbone Stage 1** | `CLIP ViT-L/14` + 4 kênh (`chB` kéo sập) | `CLIP ViT-L/14` + 3 kênh (`R@20 = 0.374`) | **`MMRet-MLLM-S1 + 2-Image Canvas`** (`R@20 = 0.449`, `Oracle20 = 0.4739`) | Giữ `Model 5 + Canvas` + nhánh **Fan-Out $M=3$** cho `G3/G4/G5` |
| **2. Cách dùng Ảnh gốc Stage 1** | Cộng `zscore(img)` ở `chA` | Giống `v2.0` (`chA ref@1 = 20.2%`) | Joint Encoder tự giải mã (`ref@1 = 0.0%`) | Tách ảnh gốc khỏi bước loang domain ở `G3/G4/G5` |
| **3. Phạt Hard Negative Stage 1** | Bước ④ theo $\tau$ ($\Delta = 0$) | Mở rộng cho `modify.old` ($\gamma = 1.0 \Rightarrow \Delta = 0$) | **Bỏ phạt vector Stage 1** (Nhánh B `[NO-GO]`, `+0.0004`) | Lọc thị giác tách biệt vật thể (`CIELAB / Gram`) cho `G3` |
| **4. Biểu diễn yêu cầu** | JSON 3 lượt vote (`K=3`), thiếu `target_caption` | JSON 1 lượt (`K=1`), có `target_caption` | **Query-Type-Aware Checklist** 5 loại (`must_have / must_keep / must_not_have`) | Thêm $M=3$ giả thuyết domain đích |
| **5. Rerank Stage 2** | **Pointwise Yes/No** (20 lượt, lệch thang đo) | **Pointwise Yes/No** gắn `src` (`Harmed` ~24–30%) | **FreeRet Visual-Grid Listwise** 2×2 `[A]–[D]` (**`Harmed` còn 6%**) | Giữ nguyên FreeRet Listwise |
| **6. Kết quả thực đo PinPoint** | `mAP@10 = 0.1454` (`NegR = 0.1658`) | `mAP@10 = 0.2380` (`NegR = 0.1989`) | **`HELD = 0.3115–0.3120`** (`+0.0094`, `95% CI > 0`, `45/9`) | *(Đã dừng do rủi ro tổng quát hóa)* |

### 2.3. Phân tích sâu 3 rủi ro của `Nhánh A+ Fan-Out` & Đánh giá tính tổng quát

1. **Rủi ro 1 — Loãng độ chính xác (*Over-Expansion / Precision Dilution*):** Nếu $M \ge 5$ hoặc 1 giả thuyết lệch domain trên kho 109K ảnh, *Target-Domain Hard Negatives* tràn vào Top-20 trước khi vào Reranker. Cách chặn là khống chế $M \le 3$, trộn RRF bảo thủ ($w_{\text{base}} \ge 0.65, w_{\text{fan}} \le 0.35$), và đặt cổng kiểm định `Oracle20` trên `TUNE` trước khi chạy VLM.
2. **Rủi ro 2 — Ranh giới `G3 Cross-Domain Transfer` vs. `G4 Broad Context`:** Ở `G3` (*bánh kem $\rightarrow$ khung ảnh*), liên kết là đặc trưng thị giác cấp thấp/trung bình (màu sắc `54,6%`, phong cách `40,3%`); còn ở `G4` (*núi tuyết $\rightarrow$ áo khoác*), liên kết là **tương thích ngữ nghĩa bối cảnh** (áo phao đỏ không trùng bảng màu trắng-xanh của tuyết). Bắt buộc phải tách nhánh cứng tại nút `DIS` (chỉ bật `CIELAB` cho `G3` có từ khóa màu) và đổi tiêu chí Checklist sang *tương thích bối cảnh* cho `G4`.
3. **Rủi ro 3 — Rò rỉ kiểm định (*Benchmark Overfitting*):** `broad_complement` chỉ có `n = 19` trên `HELD-OUT`. Phải cố định siêu tham số kiến trúc trước, chỉ tune trọng số trộn trên `TUNE`, dùng `95% Cluster Bootstrap CI`, và kiểm chứng 0-tune trên CIRR.
4. **Phán quyết về tính tổng quát:**
   - **Nhánh A hiện tại** bảo toàn tính tổng quát rất tốt (100% training-free, không dùng metadata riêng của PinPoint, `CopyPen` an toàn trên cả CIRR).
   - **Nhánh A+ (`Fan-Out + CIELAB/Gram`)** có nguy cơ trượt thành *heuristic engineering* (quá nhiều nhánh `if-else` và nhạy cảm nếu bộ định tuyến phân loại nhầm câu sửa nền trên CIRR/FashionIQ thành `cross_domain_transfer`). $\implies$ **Quyết định: Bỏ hướng `Fan-Out + CIELAB/Gram`.**

---

## Phần 3 — Bốn Nút Thắt Còn Tồn Đọng & 4 Hướng Nâng Cấp Tổng Quát 100% (Benchmark-Agnostic SOTA 2025–2026)

### 3.1. Bốn nút thắt phổ quát của Pipeline hiện tại (`0.3028 → 0.3120`)
1. **Cắt sớm ở Top-20:** Stage 2 bỏ rơi **`+0.1361 mAP@10`** ở hạng 21–50 (`Oracle20 = 0.4739` vs. `Oracle50 = 0.6100`).
2. **Mới khai thác ~5,5% dư địa `Oracle20` (`+0.0094 / +0.1711`):** Sinh JSON tự hồi quy 96 tokens trong 1 lượt bubble-up trên lưới nén `256px` vừa chậm (~26s/query), vừa chịu *positional bias*, vừa mất điểm xác suất liên tục.
3. **Bất đối xứng *Transition vs. Target State* & `ling_sens = 0.1788`:** Câu lệnh mô tả phép chuyển đổi (*delta*), còn ảnh kho mô tả trạng thái đích hoàn chỉnh; đổi cách diễn đạt làm `Precision@10` dao động ~0.18.
4. **Điểm yếu đa ảnh (`multi_image_compose`):** `MMRet-MLLM-S1` chủ yếu tiền huấn luyện trên 1 ảnh; ghép canvas `512×512` làm giảm một nửa độ phân giải mỗi ảnh gốc.

### 3.2. Bốn hướng nâng cấp thuần nguyên lý (không hardcode cho PinPoint)

1. **Hướng 1 — *System-One Logit Listwise + Multi-Round Debiased Tournament*:**
   - Dựa trên *"Multimodal Reranking Is a System One Decision"* (2026), *ZipRerank* (ICML 2026), và *FreeRet* (ICML 2026).
   - Thay vì sinh JSON 96 tokens, chỉ chạy **1 forward pass** để đọc trực tiếp `softmax(logits)` trên nhãn `["A", "B", "C", "D"]` $\rightarrow$ **nhanh hơn ~10×**, đủ ngân sách chạy **hoán vị vị trí (*Permutation Debiasing*)** và **nhiều vòng giải đấu (Swiss/Tournament)**.
2. **Hướng 2 — *Funnel Cascade 3 tầng (`Top-50 → Top-16 → Top-6`)*:**
   - `Model 5 + Canvas` (Top-50, `Oracle50 = 0.6100`) $\xrightarrow{\text{Qwen3-VL-Reranker-2B}}$ Top-16 $\xrightarrow{\text{System-One Logit Listwise 7B + Full-Res Top-6}}$ Top-10. Hoàn toàn tổng quát theo chuẩn IR.
3. **Hướng 3 — *Target-State Reconstruction + Atomic Semantics (`ASAP-CIR`, 2026)*:**
   - Thay vì 5 nhãn `query_type` cứng, tái cấu trúc mọi truy vấn thành **(a) Mô tả trạng thái đích chuẩn hóa (*Canonical Target State*)** + **(b) Thuộc tính nguyên tử có trọng số tầm quan trọng** $\rightarrow$ giảm `ling_sens` và tổng quát hóa đồng loạt trên FashionIQ, CIRR, CIRCO, PinPoint.
4. **Hướng 4 — Nâng trần Stage 1 (Backbone mới hoặc Fine-Tuning Zero-Shot tổng quát trên 1 GPU):**
   - **4A (Zero-shot):** Đổi Stage 1 sang **`Qwen3-VL-Embedding` / `VLM2Vec-V2`** (đọc đa ảnh xen kẽ tự nhiên, không cần nén canvas).
   - **4B (1 GPU 24GB, không chạm nhãn đích):** Học nhẹ **`FlowCIR`** (~1h, *Conditional Flow Matching*) hoặc **`FactEmbed` / `ReCALL`** (4–8h QLoRA trên `MegaPairs` / `MTCIR` có lọc nhiễu `QuRe`).

---

## Phần 4 — Kiểm Định Học Thuật (*Academic Fact-Check & Methodological Review*)

**Phát biểu cần kiểm định:**  
> *"Bản chất của hướng đi từ `v1, v2, v2.1, v3` cho đến `Nhánh A, B` bây giờ vẫn là ghép các module lại thành một pipeline hoàn chỉnh."*

### 4.1. Phán quyết: **ĐÚNG ~85% (*Mostly True*, kèm 1 ngoại lệ quan trọng)**
- **Phần ĐÚNG (~85%):** Toàn bộ chuỗi `v1 → v2 → v2.1 → v3 → Nhánh A` cùng thuộc hệ hình **Training-Free Modular Composition** (lắp ghép các mô hình đóng băng có sẵn qua các tầng *Parser/Checklist $\rightarrow$ Retriever $\rightarrow$ Fusion/Penalty $\rightarrow$ Reranker*), chưa tạo ra biểu diễn học mới, hàm mất mát mới hay định lý tối ưu mới.
- **Phần KHÔNG chỉ là ghép module (~15%):** Nhóm đã tạo ra **đóng góp khoa học thực nghiệm (*Hypothesis-Driven Inquiry*)** gồm 2 kết quả âm có kiểm định thống kê (`ρ_q` dưới ngưỡng Spearman ~0.66; Nhánh B `[NO-GO]` `+0.0004`) và giải phẫu định lượng dữ liệu PinPoint (`G1–G8`, *Double-Trap Hard Negatives*).

### 4.2. Áp dụng 4 hướng nâng cấp có thay đổi bản chất không?

| Hướng đi | Có đổi bản chất "ghép module" không? | Phản biện thẳng thắn (Góc nhìn Reviewer) |
| :--- | :---: | :--- |
| **Hướng 2 (Cascade 3 tầng)** | **KHÔNG (0%)** | Còn đậm tính ghép module hơn (*"trivial cascade of off-the-shelf models"*). |
| **Hướng 3 (`ASAP-CIR` Prompt)** | **KHÔNG** | Chỉ thay module prompt đầu vào; vẫn là lắp ghép pipeline đóng băng. |
| **Hướng 1 (`System-One Logit Listwise`)** | **ĐỔI MỘT PHẦN** *(nếu làm sâu toán)* | Chỉ đổi bản chất nếu tự xây **mô hình xếp hạng xác suất mới** (*Bradley-Terry / Plackett-Luce* từ ma trận logit hoán vị + cổng entropy). |
| **Hướng 4B (`FlowCIR` / `FactEmbed` / `ReCALL`)** | **CÓ — ĐỔI BẢN CHẤT THỰC SỰ** | Chuyển hẳn sang **học biểu diễn / ánh xạ mới** giải quyết tận gốc *Hard Negatives* và *Multi-Image* ngay trong không gian vector. |

**Cảnh báo *Frankenstein Pipeline*:** Tránh thấy yếu ở đâu lại nhét thêm 1 model/module mới ở đó; cần chọn dứt khoát giữa **Con đường A** (*Empirical Analysis + 1 cơ chế Rerank toán học tinh gọn*) hoặc **Con đường B** (*Học biểu diễn nhẹ trên 1 GPU*).

---

## Phần 5 — Kiểm Toán Tính Mới (*Academic Novelty Audit*)

Thang đánh giá 4 cấp độ hội nghị (CVPR / ICLR / SIGIR): **Level 0** (*Engineering*), **Level 1** (*Integration / Adaptation*), **Level 2** (*Empirical / Diagnostic Discovery*), **Level 3** (*Methodological / Algorithmic Novelty*).

### 5.1. Tính mới hiện tại của **Nhánh A**
- **Prior Art (không phải tính mới):** `MMRet-MLLM-S1` (ACL 2025), `FreeRet` Visual-Grid (ICML 2026), `RankGPT` sliding-window (EMNLP 2023), Checklist Verification (`LM-CIR` / `Less is More`, CIKM 2026), `RRF` (2009).
- **Tính mới phương pháp — `Level 1` (Clean Integration):** Gắn *Query-Type-Aware Checklist* (nới lỏng danh mục vật thể khi đổi miền) vào khung *FreeRet Visual-Grid Listwise* + `CopyPen` trên nền *2-image canvas*.
- **Tính mới thực nghiệm & chẩn đoán — `Level 2` (Điểm sáng hiện tại):** Chứng minh có kiểm định thống kê (`95% CI > 0`) việc giảm tỷ lệ `Harmed` từ **24–30% xuống còn 6%** (`45/9`), đặt trong chuỗi đối chứng chặt với 2 kết quả âm (`ρ_q`, Nhánh B) và giải phẫu *Double-Trap Hard Negatives*.

### 5.2. Ma trận tính mới của từng hướng đi đề xuất

| Hướng đi | Nếu áp dụng nguyên bản (*Prior Art*) | Cách nâng lên **Tính mới thật (`Level 3`) của riêng nhóm** |
| :--- | :--- | :--- |
| **Hướng 1:** *System-One Logit Listwise* | **`Level 1`** (*FreeRet* ICML 2026, *System One* 2026) | **Khả thi nhất (Training-Free):** Xây mô hình **Permutation-Debiased Bradley-Terry / Plackett-Luce Logit Calibration + Entropy Gating** triệt tiêu định lượng *spatial positional bias* trên lưới 2×2. |
| **Hướng 2:** *Funnel Cascade 3 tầng* | **`Level 0`** (chuẩn IR kinh điển) | Không tạo `Level 3`; chỉ dùng để tăng điểm tuyệt đối, không làm đóng góp chính. |
| **Hướng 3:** *Target-State Reconstruction* | **`Level 0–1`** (*ASAP-CIR*, 2026) | Nâng lên **`Level 2–3`** nếu chứng minh lý thuyết & thực nghiệm **Canonical Paraphrase-Invariant Target State** làm co phương sai `ling_sens` giữa 6 paraphrase mà không cần TTA. |
| **Hướng 4A:** *Đổi sang `Qwen3-VL-Embedding`* | **`Level 0`** (đổi backbone) | Chỉ dùng để chứng minh cơ chế của nhóm giữ vững mức tăng trên backbone mới hơn. |
| **Hướng 4B:** *Học nhẹ trên 1 GPU* | **`Level 1`** (tái lập `FlowCIR` / `FactEmbed`) | **Đổi hẳn sang Method Paper (`Level 3`):** Thiết kế *Multi-Image Source-Tagged Factorized Latents* (gắn nhãn `src ∈ {1,2}` cho từng latent token) hoặc *Attribute-Mismatch Hard-Negative Flow Transport*. |

---

## Tài Liệu Tham Khảo (APA 7.0)

- Attimonelli, G., et al. (2026). *Do composed image retrieval benchmarks require multimodal composition?* arXiv preprint arXiv:2605.14787. https://arxiv.org/pdf/2605.14787
- Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal rank fusion outperforms condorcet and individual rank learning methods. In *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2009)*.
- He, Y., et al. (2026). *FlowCIR: Conditional flow matching with multi-negative steering for zero-shot composed image retrieval*. In *Proceedings of the European Conference on Computer Vision (ECCV 2026)*.
- Karthik, S., Roth, K., Mancini, M., & Akata, Z. (2024). Vision-by-language for training-free compositional image retrieval (*CIReVL*). In *Proceedings of the International Conference on Learning Representations (ICLR 2024)*.
- Mahadev, A., et al. (2026). *PinPoint: Evaluation of composed image retrieval with explicit negatives, multi-image queries, and paraphrase testing*. arXiv preprint arXiv:2603.04598. https://arxiv.org/abs/2603.04598
- Moon, S., et al. (2026). *Factorized MLLM embeddings for composed image retrieval (FactEmbed)*. arXiv preprint arXiv:2611.05193. https://arxiv.org/html/2611.05193v2
- Sun, W., Yan, L., Ma, X., Wang, S., Ren, P., Chen, Z., Yin, D., & Ren, Z. (2023). Is ChatGPT good at search? Investigating large language models as re-ranking agents (*RankGPT*). In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023)*.
- Wang, L., et al. (2025). Generative zero-shot composed image retrieval (*CIG*). In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2025)*.
- Wang, Z., Qu, X., et al. (2026). *WISER: Wider search, deeper thinking, and adaptive fusion for training-free zero-shot composed image retrieval*. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026)*.
- Yang, Z., Xue, D., Qian, S., Dong, W., & Xu, C. (2024a). LDRE: LLM-based divergent reasoning and ensemble for zero-shot composed image retrieval. In *Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2024)*.
- Yang, Z., Qian, S., Xue, D., Wu, J., Yang, F., Dong, W., & Xu, C. (2024b). Semantic editing increment benefits zero-shot composed image retrieval (*SEIZE*). In *Proceedings of the 32nd ACM International Conference on Multimedia (ACM MM 2024)*.
- Zheng, et al. (2026). *Less is more: Concise retrieval and critic-based re-ranking*. In *Proceedings of the ACM International Conference on Information and Knowledge Management (CIKM 2026)*.
- Zhou, J., Xiong, Z., et al. (2025). *MegaPairs: Massive data synthesis for universal multimodal retrieval (MMRet)*. In *Proceedings of the Association for Computational Linguistics (ACL 2025)*.
- Zhu, Y., et al. (2026). *FreeRet: Training-free multimodal retrieval with neutral multiple-choice reranking*. In *Proceedings of the International Conference on Machine Learning (ICML 2026)*. https://arxiv.org/pdf/2509.24621
