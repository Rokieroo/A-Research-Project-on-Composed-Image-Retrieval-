# Hướng phát triển: CS203 PinPoint/CIRR (gồm ρ_q)

*Cập nhật: 2026-11-27. Đi kèm `LM_CIR_Project_Memory_Report.md` và `PinPoint_Query_Taxonomy_Report.md`.*

---

## 0. Nền hiện tại

| Hệ thống | PinPoint (HELD-OUT 150 query, mAP@10) | CIRR val (Avg) |
|---|---|---|
| **MMRet-MLLM-S1** (joint encoder, một lượt, không caption) | **0.298** | **78.12** |
| LM-CIR v1 caption (OpenAI CLIP-L) | 0.263 | — |
| Pipeline ρ_q tốt nhất (caption + bỏ ảnh gốc, MMRet-CLIP) | 0.222 | 70.93 (chỉ câu lệnh gốc) |

**Hệ thống chính là MMRet-MLLM.** Mọi cải tiến ở Track 1 đặt trên nền này.

Số đo thêm của MMRet-MLLM trên PinPoint (272 query):
- mAP@10 = 0.261, mAP@10_noNeg = 0.304, NegRecall@10 = 0.218.
- `ling_sens_range` = 0.228.
- ref@1 = 0.000 trên HELD-OUT (bỏ ảnh gốc không đổi gì: 0.2977 → 0.2978).

---

## Track 1: Cải thiện điểm trên MMRet-MLLM (training-free, tổng quát)

| # | Hướng | Dư địa đo được | Chi phí | Trạng thái (2026-11-27) |
|---|---|---|---|---|
| 1 | **Paraphrase TTA (Hướng B)** | `ling_sens_range` = 0.228 | Thấp | **Đã kiểm chứng (Cell 46–47):** không tăng đáng kể trên HELD-OUT |
| 2 | **Trừ phản thực / Chiếu trực giao tuyến tính (Nhánh B)** | Trần Oracle20 = `0.4739`, Oracle50 = `0.6100` | Rất thấp | **`[NO-GO]` (Cell 48–49):** `v3` tụt `-0.0353`; Selective Steering chỉ `+0.0004` (`CI [-0.0001, +0.0012]`) $\rightarrow$ đóng gói Ablation âm |
| 3 | **Đưa 2 ảnh vào MLLM (`canvas`)** | Nhóm 2 ảnh | Thấp | **Hoàn thành (Cell 46):** nâng Baseline HELD-OUT lên **`0.3028`** (`ref@1 = 0.0000`) |
| 4 | **Stage-2 Reranker: FreeRet Visual-Grid Listwise + Query-Type Checklist (Nhánh A)** | Trần Oracle20 = `0.4739` (`+0.1711`) | Trung bình (4-bit T4, ~5.8GB VRAM) | **`[GO]` (Cell 50–51):** HELD-OUT **`0.3115` (`RRF+CopyPen`, `+0.0088`, `NegR@10 = 0.2047`, `45/9`)** & **`0.3120` (`Pure Listwise+CopyPen`, `+0.0094`, `CI [+0.0035, +0.0159]`)** |

### 1.1 Hướng B: paraphrase TTA
- Sinh K = 4–5 paraphrase cho mỗi câu lệnh bằng Qwen2.5-3B, cache lên Drive, giải phóng VRAM (MMRet-MLLM chiếm 14.1 GB trên T4).
- Encode K truy vấn bằng MMRet-MLLM.
- Biến thể 1: trung bình embedding (vẫn là một vector truy vấn).
- Biến thể 2: `mean_k cos(x, q_k) − γ·std_k cos(x, q_k)` (rerank top-50).
- **Không được dùng các paraphrase có sẵn của PinPoint**: chúng là query khác trong tập kiểm tra, dùng là rò rỉ.

Đo trần trước (dùng kết quả đã lưu, vài giây):

```python
res = json.loads((OUTPUT_ROOT / "results" / f"{QUERY_TAG}_{GALLERY_TAG}" / "mmret_mllm_s1__combined.json").read_text())
def ap10(items, pos):
    pos = set(pos); hits = [x in pos for x in items[:10]]
    return sum(sum(hits[:i + 1]) / (i + 1) for i, h in enumerate(hits) if h) / max(min(len(pos), 10), 1)
Q = QUERIES[QUERIES["query_image_signature"].isin(AVAILABLE)].copy()
Q["key"] = Q["group"] + "|" + Q["positive_candidates"].map(lambda p: ",".join(sorted(p)))
Q["ap"] = [ap10(res[q]["retrieved_items"], p) for q, p in zip(Q["qid"], Q["positive_candidates"])]
g = Q.groupby("key")["ap"]
held = ~rhoq_tune_mask(Q)
for name, m in [("tất cả", np.ones(len(Q), bool)), ("HELD-OUT", held)]:
    print(f"{name}: trung bình {Q['ap'][m].mean():.4f} | paraphrase tốt nhất {g.transform('max')[m].mean():.4f} | "
          f"tệ nhất {g.transform('min')[m].mean():.4f} | trung bình theo ý định {g.transform('mean')[m].mean():.4f}")
print("số ý định:", g.ngroups, "| paraphrase/ý định:", round(Q.groupby("key").size().mean(), 2))
```

- "Trung bình" phải gần 0.261 (cả tập) và 0.298 (HELD-OUT). Nếu lệch nhiều, công thức AP khác evaluator chính thức.
- Hướng B đáng làm nếu "tốt nhất" cao hơn "trung bình" rõ rệt (ví dụ +0.05 trở lên).

### 1.2 Hướng A: trừ phản thực
- `q_edit = f(ảnh gốc, câu lệnh)`, `q_null = f(ảnh gốc, "the same image")`.
- Điểm: `s(x) = x · (q_edit − λ·q_null)`, vẫn là **một vector truy vấn**, chạy qua khung như mọi model.
- Thử λ ∈ {0.25, 0.5, 1.0}, chọn trên nửa TUNE. Xem kèm NegRecall và `ref@1`.
- Đây là dạng đúng hơn của ρ_q: thay vì đoán một con số ρ cho mỗi query, dùng chính mô hình để ước lượng phần "giống ảnh gốc" cho từng ứng viên. Không cần ρ̂, không cần nhãn.
- Rủi ro: λ lớn làm kết quả trôi sang ảnh "khác ảnh gốc" nhưng không đúng ý. Ý tưởng giống classifier-free guidance / contrastive decoding; cần tra xem đã có ai áp cho embedding CIR chưa.

### 1.3 Nguyên tắc chung
- Chọn λ, γ, K trên nửa TUNE (`rhoq_tune_mask`), xem HELD-OUT một lần ở cuối.
- Mọi cấu hình thắng phải kiểm lại trên CIRR (cùng cấu hình, không tune lại).
- Báo cáo kèm NegRecall và `ling_sens_range` để biết mức tăng đến từ đâu.

---

## Track 2: ρ_q, track phân tích (đóng góp khoa học chính)

### 2.1 Đã có (đủ để viết)

**Cách đo.** Trục phân vị p(x): bất biến với biến đổi đơn điệu của backbone, tính theo gallery.
- PinPoint: p\* P10/P25/P50/P75/P90 = 0.649 / 0.905 / 0.989 / 0.996 / 0.999; p_neg = 0.928 / 0.970 / 0.987 / 0.995 / 0.997. Trung vị như nhau, **đuôi dưới khác hẳn**; đó là nơi duy nhất prior có sức phân biệt.
- CIRR: p\* P10/P50/P90 = 0.881 / 0.992 / 0.999; 53% query có p\* ≥ 0.99.

**Dư địa oracle (dải V3 với ρ = p\*, DÙNG NHÃN).**
- CIRR, nền câu lệnh: 69.93 → **74.53** Avg (HELD-OUT, +4.6).
- CIRR, nền caption: 65.59 → 69.33 (+3.7).
- PinPoint: 0.205 → 0.229 mAP@10 (+0.025), trong đó **+0.017 chỉ do bỏ ảnh gốc** (`noref`).

**Ngưỡng chất lượng của ρ̂ (oracle có nhiễu, giữ phân phối p\*).**

| Spearman | CIRR Avg, nền câu lệnh (nền 70.93) | CIRR Avg, nền caption (nền 65.59) |
|---|---|---|
| 0.50 | 69.52 | 63.90 |
| 0.75 | 71.67 | 66.16 |
| 0.90 | 73.25 | 67.68 |
| 1.00 | 75.32 | 69.33 |

- Ngưỡng hoà vốn khoảng **0.66** (nền câu lệnh) và **0.69** (nền caption): ổn định giữa hai nền chữ.
- Ngưỡng phụ thuộc hình dạng dải đã cố định trước (β = 1, σ = 0.15); không phải hằng số tự nhiên.
- PinPoint: đường cong nhiễu (150 query, một seed); chỉ xác nhận cùng chiều.

**Các bộ ước lượng không cần nhãn.**

| Bộ ước lượng | Spearman PinPoint | Spearman CIRR |
|---|---|---|
| E1: cos(caption đích, caption gốc) | 0.11 | 0.26 |
| E4: PRF, trung vị p(x) top-20 theo caption | 0.25 | 0.52 |

Cả hai đều dưới ngưỡng. E4 đúng mức (phân phối ρ̂ khớp p\*) nhưng sai theo từng query.

**Kết quả âm có kiểm chứng.**
- Học trọng số ảnh w(ρ̂) không giúp, kể cả khi dùng ρ oracle.
- Ảnh gốc không có ích ở bước truy hồi trên cả hai benchmark.
- Hai benchmark cần kênh chữ ngược nhau: CIRR cần câu lệnh (caption tụt 5.3 Avg), PinPoint cần caption.
- Phát hiện về giao thức: bảng `drop_ref` cho thấy model hay sao chép được lợi nhiều hơn khi bỏ ảnh gốc (caption MMRet-CLIP +0.017, LM-CIR v1 +0.003).
- **Joint encoder tự giải lỗi sao chép**: ref@1 = 0 với MMRet-MLLM, so với 0.23 của late fusion cùng caption.

**Khung lý thuyết.** Late fusion α cố định và định tuyến edit/context là trường hợp đặc biệt của V1; V2 tương đương trọng số ảnh khác nhau cho từng ứng viên. Giải thích vì sao các cách trộn tuyến tính chạm trần: chỉ có một tham số vô hướng về độ giống, trong khi thứ phân biệt ảnh đúng là thuộc tính được sửa.

### 2.2 Còn nên làm (rẻ)
- **Dư địa oracle của ρ trên MMRet-MLLM** (và phân phối p\*/p_neg trên nền này).
  - Nếu gần 0: joint encoder đã nội hoá toàn bộ "ngân sách giống ảnh gốc", không chỉ phần chống sao chép.
  - Đây là câu nối giữa Track 2 và Track 1.

### 2.3 Hướng phát triển (đưa vào report, không làm bây giờ)
- Bộ dự đoán ρ có giám sát nhẹ: train trên tập train của CIRR, mục tiêu Spearman ≥ 0.7, áp nguyên sang PinPoint để thử tính tổng quát.
- σ theo độ bất định của từng query (quantile regression): dải rộng khi không chắc, có thể hạ ngưỡng hoà vốn.

---

## Track 3: Báo cáo

**Câu hỏi nghiên cứu:** *"Khi nào prior về độ giống ảnh gốc giúp được CIR, và joint encoder đã học được nó chưa?"*

Khung đề xuất:
1. Đặt vấn đề: lỗi sao chép ảnh gốc của late fusion; giả thuyết ρ_q.
2. Phương pháp đo: trục phân vị, p\*/p_neg, oracle, oracle có nhiễu.
3. Kết quả trên late fusion: dư địa có thật nhưng cần Spearman ≳ 0.66; bộ ước lượng không cần nhãn chưa đạt.
4. Joint encoder làm baseline mạnh; ref@1 = 0; dư địa oracle trên nền này (mục 2.2).
5. Cải tiến từ Track 1 (nếu có).
6. Hạn chế: HELD-OUT PinPoint chỉ 150 query (nhiều paraphrase) nên nhiễu; siêu tham số cố định trước; novelty của Hướng A/B chưa được tra cứu đầy đủ.

**Không nên khẳng định:**
- ρ_q là phương pháp mới vượt baseline.
- ρ_q giải quyết lỗi sao chép (việc đó do luật bỏ ảnh gốc hoặc joint encoder làm).
- Ngưỡng 0.66 là hằng số tự nhiên.

---

## Các hướng nên dừng

- w(ρ̂) theo khoảng (vô ích kể cả với oracle).
- Pipeline caption cho bước truy hồi.
- Scene graph editing (nhiều bước, lỗi lan truyền, mất thông tin hơn caption).
- Đồ thị lan truyền có cạnh âm từ ảnh gốc (quy về prior độ giống, cùng thất bại với V3).
- Tune thêm hình dạng dải V3 trên PinPoint.

---

## Thứ tự ngay tiếp theo (Cập nhật 2026-11-27)

1. **[Đã xong]** Báo cáo phân tích định tính 7,635 truy vấn PinPoint (`PinPoint_Query_Taxonomy_Report.md/.html` + 12 biểu đồ).
2. **[Đã xong]** Kiểm chứng Nhánh B (`[NO-GO]`, đóng gói Ablation âm) và Nhánh A — FreeRet Visual-Grid Listwise + Checklist (`[GO]`, `0.3028 → 0.3115 / 0.3120`, `95% CI > 0`, `Helped/Harmed = 45/9`, tỷ lệ `Harmed` chỉ 6%).
3. **[Tiếp theo — 0 GPU]** Thử *Query-Type-Aware Fusion* trên cache Nhánh A (xử lý nhóm `broad_complement` đang `-0.0016`) và xuất bảng Ablation cuối cùng (`Baseline` vs `Nhánh B` vs `Nhánh A ± CopyPen`).
4. **[Tùy chọn nâng trần]** Thử Cascade 2 tầng Stage-2 (`Qwen3-VL-Reranker-2B` rút gọn Top-50 → Top-20, sau đó FreeRet Listwise 7B) để khai thác dư địa `Oracle50 = 0.6100`.
5. **[Hoàn thiện]** Chạy kiểm chứng chéo Nhánh A trên tập con **CIRR** (nếu cần cho paper) và ghép số liệu với teammate để hoàn thiện báo cáo cuối kỳ.

---

## Tài liệu tham khảo (từ lượt quét nhanh, chưa đọc toàn văn)

- PinPoint (arXiv 2603.04598, CVPR 2026): https://arxiv.org/abs/2603.04598
- MM-Embed (arXiv 2411.02571, ICLR 2025): https://arxiv.org/html/2411.02571
- U-MARVEL (arXiv 2507.14902, ICLR 2026): https://arxiv.org/html/2507.14902v2
- ReCALL (arXiv 2602.01639): https://arxiv.org/html/2602.01639v2
- Factorized MLLM Embeddings for CIR (arXiv 2611.05193): https://arxiv.org/html/2611.05193v2
- QuRe (arXiv 2507.12416): https://arxiv.org/pdf/2507.12416
- FreeRet (arXiv 2509.24621): https://arxiv.org/pdf/2509.24621
- RetLLM (arXiv 2602.22278): https://arxiv.org/html/2602.22278
- Do CIR Benchmarks Require Multimodal Composition? (arXiv 2605.14787): https://arxiv.org/pdf/2605.14787
- Survey on CIR (arXiv 2502.18495): https://arxiv.org/pdf/2502.18495
- Survey TOMM 2025 (doi 10.1145/3723879), có trong thư mục `CS203 - Scientific Method/3723879.pdf`
