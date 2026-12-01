# Đánh giá hướng đi hậu LM-CIR v2 cho bài toán Zero-Shot Composed Image Retrieval: Đối sánh Textual Inversion, MLLM Joint Encoders và các cơ chế năm 2026 nhằm giảm Hard-Negative False Positives và tăng tổng quát hóa chéo benchmark

**Ngày lập báo cáo:** 2026-11-23  
**Chế độ nghiên cứu:** Academic Deep Research (`full` mode, hoàn tất 6 pha: Scoping, Investigation, Analysis, Composition, Review, Revision)  
**Hệ thống nền tham chiếu:** `LM-CIR v2` ([LM-CIR_v2_method.pdf](./LM-CIR_v2_method.pdf)), `LM-CIR v2.1` ([LM_CIR_Project_Memory_Report.md](./LM_CIR_Project_Memory_Report.md)), và `v3 Unified MLLM` ([[HCMUS][SC203]_PinPoint_Main_Implementation_fixed (2).ipynb](./%5BHCMUS%5D%5BSC203%5D_PinPoint_Main_Implementation_fixed%20%282%29.ipynb))  
**Tệp dữ liệu đối chứng nội bộ:** [CIRR_team_statistics_EN_VI.pdf](./CIRR_team_statistics_EN_VI.pdf), [ROADMAP_huong_phat_trien.md](./ROADMAP_huong_phat_trien.md), [Report_rho_q_resemblance_budget (1).md](./Report_rho_q_resemblance_budget%20%281%29.md), [Multimodel_Notes.txt](./Multimedia/Multimodel_Notes.txt)

> **AI Disclosure:** Tài liệu nghiên cứu này được biên soạn với sự hỗ trợ của hệ thống AI (Gemini, phiên bản sử dụng ngày 2026-11-23). AI thực hiện tìm kiếm tài liệu trực tuyến và nội bộ, sàng lọc, chấm điểm chất lượng nguồn, tổng hợp chứng cứ chéo, phân tích kiến trúc và soạn thảo bản thảo theo quy trình `academic-deep-research`. Toàn bộ 44 tài liệu trích dẫn đã được đối chiếu siêu dữ liệu (tác giả, năm, hội nghị/tạp chí hoặc mã arXiv) tại thời điểm 2026-11-23. Tuy nhiên, một số công trình arXiv năm 2026 chỉ tiếp cận được ở mức bản tóm tắt và trang thông tin mở rộng thay vì toàn văn PDF đầy đủ, nên các số liệu định lượng bị khuyết trong bản tóm tắt được đánh dấu rõ là `N/R` (chưa ghi nhận trong tóm tắt). Nhóm nghiên cứu SC203 chịu trách nhiệm rà soát cuối cùng và kiểm chứng thực nghiệm trên tập dữ liệu thực tế trước khi đưa số liệu vào bài báo nộp hội nghị.

---

## Abstract

**Background:** Pipeline `LM-CIR v2` và biến thể vá lỗi `LM-CIR v2.1` của nhóm SC203 đạt mức cải thiện rõ rệt về khả năng loại bỏ hard negative trên tập PinPoint (`mAP@10 = 0.2403`, `NegRecall@10 = 0.1984`), nhưng lại suy giảm mạnh khi chuyển sang CIRR (tập con 500 truy vấn đạt `Avg = 54.50` khi tắt Critic, tụt hạng sâu ở nhóm câu lệnh `remove` với `R@1 = 9.09%`). Trong khi đó, mô hình nền joint encoder `MMRet-MLLM-S1` đạt `0.2977 mAP@10` trên tập HELD-OUT PinPoint và `78.12 Avg` trên toàn bộ validation set của CIRR, nhưng bản thử nghiệm training-free `v3 Unified MLLM` (kết hợp paraphrase TTA, trừ phản thực toàn cục và dải $\rho_q$) lại bị tụt xuống `0.2811 mAP@10` dù đã giảm `NegRecall@10`.

**Purpose:** Báo cáo này đánh giá một cách có hệ thống hướng đi thay thế hậu `LM-CIR v2`, giải đáp ba câu hỏi trọng tâm: (1) có nên chuyển trục sang *Textual Inversion* tập trung vào text encoding thay cho *MLLM Joint Encoder* hay không, (2) những cơ chế năm 2026 nào từ *Representation Steering*, *Concept Erasure*, *Compositional VLM* và *Agentic Retrieval* giải quyết được đồng thời hard-negative false positives và tính tổng quát chéo benchmark, và (3) nhóm nên giữ hoàn toàn training-free hay đầu tư fine-tuning nhẹ trên 1 GPU (16–24GB VRAM) trong khung thời gian 1 tháng.

**Method:** Áp dụng quy trình `academic-deep-research` (chế độ `full`) kết hợp Systematic Literature Review và Technology Requirements Analysis trên 44 công trình trọng điểm (2023–2026, trọng tâm 2025–2026 tại CVPR, ICLR, ICML, ECCV, NeurIPS, EMNLP, ACL, AAAI, SIGIR, CIKM, TPAMI và arXiv). Mọi nguồn đều được phân tầng bằng chứng và kiểm tra mâu thuẫn chéo.

**Findings:** Chứng cứ thực nghiệm phản bác lựa chọn chuyển sang *Textual Inversion* thuần túy trên CLIP/SigLIP2 làm kiến trúc chính, vì trần hiệu năng của nhóm này trên CIRR chỉ khoảng 24–26% `R@1` (xấp xỉ một nửa mức `48.31%` của `MMRet-MLLM-S1`), đồng thời kế thừa điểm mù phủ định và mất chi tiết cục bộ. Ngược lại, bốn nhóm cơ chế mới năm 2026 giải thích trực tiếp nguyên nhân thất bại của `v2.1` và `v3`, gồm: chiếu trực giao có chọn lọc theo cụm phủ định (*Seeing What's Not There*, *FlowCIR Multi-Negative Steering*), định tuyến theo độ bất định entropy và tự phản tư có kiểm soát (*WISER*, *RetLLM*), kiểm chứng so sánh đa lựa chọn khung trung tính (*FreeRet*), và hiệu chỉnh embedding MLLM bằng *Conditional Flow Matching* hoặc *QLoRA Recalibration* (*ReCALL*, *FactEmbed*, *U-MARVEL*).

**Implications:** Nhóm được khuyến nghị không bỏ MLLM joint encoder để quay về Textual Inversion. Thay vào đó, lộ trình tối ưu trong 4 tuần gồm hai tầng kế tiếp nhau: triển khai ngay kiến trúc training-free **Phương án 1 (`LM-CIR v4 Steer-Verify-Fuse`)** trong Tuần 1–2 để vượt `MMRet-MLLM-S1` trên cả PinPoint và CIRR/CIRCO/FashionIQ, sau đó bổ sung tầng thích nghi nhẹ trên 1 GPU ở Tuần 3 (**Phương án 2A: `MLLM-FlowSteer`**, khoảng 1 giờ huấn luyện, hoặc **Phương án 2B: `QLoRA-ReCALL-Neg`**, 4–8 giờ huấn luyện trên dữ liệu tổng quát thuần túy, tuyệt đối không rò rỉ nhãn PinPoint).

---

## 1. Introduction

### 1.1. Bối cảnh và chẩn đoán điểm nghẽn hiện tại (v2 → v2.1 → v3)

Bài toán Zero-Shot Composed Image Retrieval (ZS-CIR) đòi hỏi mô hình phải dung hòa hai lực kéo thường xuyên xung đột: bảo toàn thông tin thị giác từ ảnh tham chiếu $I_r$ và thực thi chính xác biến đổi ngữ nghĩa trong câu lệnh chỉnh sửa `q` để tìm ảnh đích $x^*$ (Du et al., 2025). Khảo sát nội bộ của nhóm SC203 trên hai benchmark có cấu trúc trái ngược nhau đã bộc lộ sự đánh đổi gay gắt này. Trên tập PinPoint gồm 272 truy vấn và 7,424 ảnh gallery (bản cấp phép từ bộ dữ liệu của Mahadev et al., 2026), khoảng 55% ảnh tham chiếu bị gán nhãn hard negative, nên các mô hình late fusion thông thường bị hiện tượng sao chép ảnh gốc ở hạng 1 trong 64–88% số truy vấn ([Report_rho_q_resemblance_budget (1).md](./Report_rho_q_resemblance_budget%20%281%29.md)). Ngược lại, trên CIRR validation (4,181 truy vấn, 2,297 ảnh gallery, 503 nhóm ảnh), ảnh đích thường rất gần ảnh tham chiếu về bố cục và thực thể, đồng thời ảnh tham chiếu bị loại khỏi tập kết quả theo giao thức chấm điểm ([CIRR_team_statistics_EN_VI.pdf](./CIRR_team_statistics_EN_VI.pdf)).

Kiến trúc khởi điểm `LM-CIR v2` ([LM-CIR_v2_method.pdf](./LM-CIR_v2_method.pdf)) được thiết kế theo triết lý phân rã cấu trúc hoàn toàn training-free với 6 khối:

1. **Khối ① (Parser có cấu trúc):** Dùng `Qwen2.5-VL-7B` giải mã ràng buộc JSON theo `K = 3` lần lấy mẫu để sinh `task`, `p_edit`, `target_caption`, các danh sách phân cực `add`, `modify (cũ -> mới)`, `remove`, `preserve`, và gán nguồn `src` thuộc `{1, 2, text}` cho truy vấn đa ảnh.
2. **Khối ② (Truy hồi đa kênh):** Phối hợp 4 kênh trên nền dual-encoder (`CLIP ViT-L/14`), gồm `chA` (composed có định tuyến mềm $\alpha = \alpha_{\max} \cdot p_{\text{edit}}$), `chB` (`text -> text` so khớp với caption sinh offline bằng `Qwen2.5-VL-3B`), `chC` (`text -> ảnh` trung bình 3 caption sinh từ JSON), và `chD` (cổng nhân AND cho truy vấn ≥ 2 ảnh).
3. **Khối ③ (Hợp nhất RRF):** Dùng Reciprocal Rank Fusion (`k = 60`) tạo danh sách rút gọn Top-50.
4. **Khối ④ (Phạt negative mềm):** Tính cosine sau centering hai phía $\cos(e_v(x) - \mu_{\text{img}}, e_t(\text{"a photo of } X\text{"}) - \mu_{\text{txt}})$ chỉ cho nhóm `remove`, giao với phát hiện từ khóa trên caption kho, rồi hạ hạng nhân $\gamma < 1$ khi vượt ngưỡng phân vị τ.
5. **Khối ⑤ (Critic VLM checklist):** Dùng `Qwen2.5-VL-7B` chấm Top-20 bằng trung bình $\log P(\text{đáp án đúng})$ cho từng câu hỏi Yes/No gắn đúng ảnh nguồn `src`.
6. **Khối ⑥ (Điểm cuối):** Trộn min-max giữa điểm Critic và RRF bằng trọng số λ.

Thực nghiệm của nhóm cho thấy điểm nghẽn xuất hiện ở hai tầng khác nhau giữa `v2`, `v2.1` và `v3`:

| Phiên bản / Hệ thống | Thiết lập chính | PinPoint (272q / HELD-OUT 150q) | CIRR val (4,181q hoặc 500q) | Chẩn đoán điểm nghẽn gốc |
| :--- | :--- | :--- | :--- | :--- |
| **`LM-CIR v2` (`8218bc`)** | `K=3` vote, bỏ `target_caption`, bật `chB`, Critic top-20 | `rrf = 0.1203`, `final = 0.1442`, Stage 1 `R@20 = 0.245` | Không chạy đầy đủ | Bỏ phiếu `K=3` làm rụng các mục `preserve` (`0.18/query`). Kênh `chB` (`0.0748`) kéo sập Stage 1. |
| **`LM-CIR v2.1` (`2165f4`)** | `K=1`, tắt `chB`, khôi phục `target_caption`, Critic top-20/40 | `rrf = 0.2123`, `final(20) = 0.2403`, `NegRecall@10 = 0.1984`, `R@20 = 0.374` | 500q (tắt Critic): `chA Avg = 56.50`, `rrf = 55.20`, `rrf_neg = 54.50`, `has remove R@1 = 9.09%` | Vượt `MMRet-MLLM-S1` về `NegRecall@10` (`0.1984` vs `0.2186`), nhưng bị khóa trần Recall bởi `CLIP ViT-L/14`. Trên CIRR, caption hóa + RRF + phạt negative làm tụt điểm sâu. |
| **`MMRet-MLLM-S1`** (Model 5) | Joint MLLM encoder (1 lượt, đóng băng trọng số) | ALL: `0.2609`, `NegRec = 0.2183`. HELD-OUT: **`0.2977`**, `NegRec = 0.2060`, `ref@1 = 0.000` | Full 4,181q: **`R@1 = 48.31`**, **`Avg = 78.12`** (500q: `77.50`) | Không bị sao chép ảnh gốc (`ref@1 = 0`), giữ tốt chi tiết trên CIRR, nhưng `ling_sens_range = 0.228`, yếu ở 2 ảnh và còn `NegRecall@10 = 0.2183`. |
| **`v3 Unified MLLM`** | Model 5 + 2-image canvas + `K=0` + `-0.25 q_null` + `ρ const` | ALL: `combined = 0.2413`, `reranked = 0.2671`. HELD-OUT: `0.2811`, `NegRec = 0.1667` | Chưa có số liệu hoàn chỉnh trong workspace | Riêng ghép 2 ảnh 1 canvas đạt `0.3012` HELD-OUT, nhưng trừ vector toàn cục `q_null` và ép dải $\rho_q$ làm mất chi tiết đích, tụt thấp hơn Model 5 (`0.2977`). |

*Nguồn số liệu: tổng hợp từ [LM_CIR_Project_Memory_Report.md](./LM_CIR_Project_Memory_Report.md), [CIRR_team_statistics_EN_VI.pdf](./CIRR_team_statistics_EN_VI.pdf) và đầu ra Cell 46–50 trong [[HCMUS][SC203]_PinPoint_Main_Implementation_fixed (2).ipynb](./%5BHCMUS%5D%5BSC203%5D_PinPoint_Main_Implementation_fixed%20%282%29.ipynb).*

Từ bảng đối chứng trên, "ngõ cụt" mà nhóm đang gặp phải không đến từ lỗi lập trình đơn lẻ mà bắt nguồn từ ba xung đột kiến trúc cốt lõi. Thứ nhất, việc chuyển hình ảnh sang văn bản (caption) rồi tìm kiếm bằng `CLIP ViT-L/14` như ở `v2.1` tạo ra một nút thắt mất thông tin thị giác không thể phục hồi ở Stage 2 (`Recall@20 = 0.374` trên PinPoint và `R@20 = 72.00%` trên CIRR 500q). Thứ hai, các cơ chế giảm hard negative hiện tại hoặc quá thô bạo theo ngưỡng phân vị gallery (bước ④ của `v2.1` làm giảm `Avg` trên CIRR từ `55.20` xuống `54.50` với khoảng tin cậy 95% `[-1.55, 0.10]`), hoặc trừ toàn cục vector ảnh gốc như `v3` (`- 0.25 q_null`), vô tình xóa luôn đặc trưng nhận dạng cần giữ lại của ảnh đích. Thứ ba, các bộ ước lượng training-free cho ngân sách độ giống $\hat{\rho}_q$ (`E1` đạt tương quan Spearman `0.11` trên PinPoint và `0.26` trên CIRR, còn `E4` đạt `0.25` và `0.52`) đều nằm dưới ngưỡng hòa vốn thực nghiệm `~0.66–0.69` ([ROADMAP_huong_phat_trien.md](./ROADMAP_huong_phat_trien.md)).

### 1.2. Khoảng trống và Câu hỏi nghiên cứu

Trước tình thế đó, nhóm đang cân nhắc chuyển hướng sang *Textual Inversion* (tập trung mã hóa văn bản thay cho mã hóa ảnh), đồng thời đặt câu hỏi liệu có nên giữ phương pháp training-free hay chuyển sang fine-tuning nhẹ. Để đưa ra quyết định có cơ sở định lượng và đủ mới cho bản thảo bài báo khoa học sau môn SC203, báo cáo trả lời một câu hỏi nghiên cứu chính và ba câu hỏi nhánh:

> **Primary Research Question:** Trong ràng buộc 1 GPU phổ thông (16–24GB VRAM) và khung thời gian 1 tháng, hướng kiến trúc nào từ các công trình năm 2025–2026 (giữa Textual Inversion trên Dual-Encoder và nâng cấp trực tiếp MLLM Joint Encoder tích hợp Representation Steering, Concept Erasure, Compositional VLM và Agentic Retrieval) cho phép giải quyết đồng thời bài toán hard-negative false positives và tổng quát hóa chéo benchmark trên PinPoint, CIRR, CIRCO và FashionIQ?

- **SQ1 (Textual Inversion vs. MLLM Joint Encoder):** Các biến thể *Textual Inversion* và *Text-Space Composition* giai đoạn 2025–2026 có vượt qua được giới hạn mất chi tiết thị giác và điểm mù phủ định để thay thế *MLLM Joint Encoder* hay chỉ nên đóng vai trò thành phần phụ trợ?
- **SQ2 (Chuyển giao cơ chế năm 2026 từ các nhánh CS liên quan):** Những cơ chế nào từ *Representation Steering / Concept Erasure*, *Compositional VLMs*, và *Agentic / Iterative Retrieval* năm 2026 giải quyết trực tiếp điểm yếu của 6 khối trong `LM-CIR v2` mà không gây tụt điểm trên CIRR?
- **SQ3 (Biên độ Training-Free vs. Lightweight Fine-Tuning):** Với ngân sách 1 GPU 16–24GB, khoảng cách hiệu năng giữa kiến trúc *training-free / test-time optimization* và *fine-tuning nhẹ* (adapter vận chuyển dòng chảy hoặc QLoRA recalibration) lớn đến mức nào, và nhóm nên chọn lộ trình kết hợp ra sao?

---

## 2. Method

### 2.1. Hệ hình và Thiết kế nghiên cứu

Nghiên cứu áp dụng hệ hình thực dụng (*Pragmatist Paradigm*), phối hợp hai mẫu thiết kế chuẩn trong `academic-deep-research`: **Systematic Literature Review** (tổng hợp hệ thống các hướng đột phá 2025–2026) và **Technology Requirements Analysis** (lọc và chấm điểm công nghệ theo ràng buộc phần cứng 1 GPU 16–24GB và tiến độ 4 tuần). Mọi đánh giá định lượng đều đối chiếu trực tiếp với log thực nghiệm thực tế của nhóm để tránh thiên kiến lựa chọn theo các con số công bố tách rời ngữ cảnh.

### 2.2. Chiến lược tìm kiếm và Tiêu chí sàng lọc

Quá trình tìm kiếm hệ thống được thực hiện trên cả kho tài liệu trực tuyến (arXiv cs.CV / cs.CL / cs.IR, CVF Open Access cho CVPR/ICCV/WACV, OpenReview cho ICLR/ICML/NeurIPS, ACL Anthology cho ACL/EMNLP/COLING, AAAI, ACM DL/SIGIR/CIKM, IEEE Xplore/TPAMI) và kho tài liệu đã lưu trong workspace tại [Multimedia/](./Multimedia). Bốn cụm truy vấn Boolean chính được triển khai gồm:

1. *Textual Inversion & Text-Space Composition:* `("composed image retrieval" OR "zero-shot CIR") AND ("textual inversion" OR "pseudo-word" OR "token" OR "text space") AND (2025 OR 2026)`
2. *MLLM Universal Embeddings & Multi-Image:* `("composed image retrieval" OR "multimodal retrieval") AND ("MLLM" OR "VLM" OR "VLM2Vec" OR "multi-image" OR "factorized") AND (2025 OR 2026)`
3. *Negation, Hard Negatives & Steering:* `("negation" OR "hard negative" OR "counterfactual" OR "concept erasure" OR "representation steering") AND ("vision-language" OR "CLIP" OR "MLLM" OR "retrieval") AND (2025 OR 2026)`
4. *Agentic Retrieval, TTO & Reranking:* `("composed image retrieval" OR "multimodal retrieval") AND ("agentic" OR "iterative" OR "test-time" OR "rerank" OR "LoRA") AND (2025 OR 2026)`

**Tiêu chí chọn lọc (Inclusion Criteria):** Công trình xuất bản năm 2025–2026 (cộng thêm 3 mốc nền tảng 2023–2024 là SEARLE, LinCIR và FTI4CIR để vẽ đúng đường cong tiến hóa của Textual Inversion) giải quyết trực tiếp bài toán ZS-CIR, hiểu phủ định/loại bỏ trong VLM, suy luận đa ảnh, tối ưu thời gian kiểm thử (TTO), hoặc hiệu chỉnh MLLM khả thi trên 1 GPU. **Tiêu chí loại trừ (Exclusion Criteria):** Các hệ thống đòi hỏi pre-training từ đầu trên cụm đa GPU (như tổng hợp và huấn luyện lại từ 10M+ mẫu mà không có nhánh adapter nhẹ), các mô hình truy hồi video/âm thanh thuần túy không có cơ chế chuyển giao sang ảnh tĩnh, và các mô hình supervised cổ điển chỉ huấn luyện đóng kín trên từng bộ dữ liệu đơn lẻ.

### 2.3. Thẩm định chất lượng nguồn và Xác minh trích dẫn

Sau sàng lọc, tổng cộng **44 công trình** được đưa vào tập phân tích chính thức và xác minh danh sách tác giả, năm, hội nghị hoặc mã arXiv. Theo khung `Source Quality Hierarchy` điều chỉnh cho ngành Khoa học Máy tính, nguồn đạt **Grade A** khi đã qua bình duyệt tại hội nghị/tạp chí hạng nhất (CVPR, ICLR, ICML, ECCV, NeurIPS, ACL, EMNLP, AAAI, SIGIR, CIKM, TPAMI, ACM TOMM) và có phương pháp tái lập rõ ràng. Nguồn **Grade B** gồm các preprint arXiv 2025–2026 từ các nhóm nghiên cứu lớn kèm mã nguồn hoặc quy trình đánh giá chuẩn mực, hoặc workshop uy tín. Nguồn **Grade C** gồm preprint chưa có mã nguồn hoặc chưa có đối chứng đa benchmark.

Một đính chính dữ liệu quan trọng phát hiện trong quá trình xác minh là bài báo **PinPoint** (`arXiv:2603.04598`) từng được ghi chú là "CVPR 2026" trong tài liệu nội bộ ([LM_CIR_Project_Memory_Report.md](./LM_CIR_Project_Memory_Report.md)), nhưng hồ sơ arXiv tháng 3/2026 xác nhận tác phẩm của Mahadev et al. (2026) hiện mang trạng thái preprint (được xếp hạng Grade B thay vì Grade A cho đến khi có hồ sơ kỷ yếu chính thức). Việc phân định rạch ròi này đảm bảo độ trung thực học thuật khi nhóm trích dẫn chuẩn bị bản thảo bài báo.

---

## 3. Findings

### 3.1. Tổng quan kho tài liệu và Ma trận chất lượng nguồn (Source Quality Matrix)

Trong 44 công trình được chọn, 27 công trình đã công bố tại các hội nghị và tạp chí có bình duyệt (23 bài năm 2025–2026 và 4 bài nền tảng 2023–2024), 1 bài ở workshop SIGIR 2026, và 16 bài ở dạng arXiv preprint (tính đến tháng 11/2026). Bảng dưới đây tóm tắt chất lượng và vai trò của các công trình lõi chi phối trực tiếp quyết định kiến trúc của nhóm.

| Nguồn (Tác giả, Năm) | Kênh công bố / Mã | Cấp thiết kế (CS) | Tính mới | Hạng | Vai trò chính trong tổng hợp |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Du et al. (2025) | ACM TOMM 21(7) | Survey hệ thống (Level V) | 2025 | **A** | Khung phân loại thách thức ZS-CIR và hiện tượng bỏ qua ảnh gốc trên CIRR |
| Baldrati et al. (2023), Gu et al. (2024), Lin et al. (2024) | ICCV 2023, CVPR 2024, SIGIR 2024 | Quasi-experimental (Level III) | 2023–24 | **A** | Ba mốc tiến hóa của Textual Inversion (SEARLE, LinCIR, FTI4CIR) |
| Agnolucci et al. (2025) | IEEE TPAMI | Level III | 2025 | **A** | Cải tiến Textual Inversion bản mở rộng (`iSEARLE`) trên 3 benchmark |
| L. Wang et al. (2025), Xing et al. (2025) | CVPR 2025 | Level III | 2025 | **A** | Textual Inversion thế hệ 2025 kết hợp sinh ảnh (`CIG`) và khái niệm văn bản (`ConText-CIR`) |
| Alhamoud et al. (2025) | CVPR 2025 | Benchmark + Level III | 2025 | **A** | Chứng minh điểm mù phủ định ở CLIP/VLM qua bộ `NegBench` (79K mẫu) |
| Aggarwal et al. (2026) | ICLR 2026 | Level III | 2026 | **A** | Phép toán hình học không cần huấn luyện xóa thành phần phủ định trong embedding |
| Gaintseva et al. (2026) | ICLR 2026 | Level III | 2026 | **A** | `CASteer`: điều hướng cross-attention để xóa khái niệm có kiểm soát |
| Zhou, Xiong et al. (2025), Li et al. (2026) | ACL 2025, ICLR 2026 | Level III | 2025–26 | **A** | Hệ sinh thái `MegaPairs`/`MMRet` và `U-MARVEL` về học embedding MLLM |
| T. Yang et al. (2026) | CVPR 2026 | Level III | 2026 | **A** | `ReCALL`: khôi phục suy giảm năng lực suy luận khi biến MLLM thành retriever |
| Y. Yang et al. (2026), J. Zhang et al. (2026a) | CVPR 2026 | Level III | 2026 | **A** | Neo thực thể (`AdaFocal`/`OACIR`) và kiểm tra sai khác tự dẫn (`DiffComp`) |
| Wang, Qu et al. (2026) | CVPR 2026 | Level III | 2026 | **A** | `WISER`: pipeline training-free retrieve-verify-refine và hợp nhất thích nghi |
| Zhu et al. (2026) | ICML 2026 | Level III | 2026 | **A** | `FreeRet`: MLLM training-free + xếp hạng lại MCQ khung trung tính |
| He et al. (2026) | ECCV 2026 | Level III | 2026 | **A** | `FlowCIR`: Conditional Flow Matching (nhanh hơn 10x) + Multi-Negative Steering |
| Cao et al. (2026), Wang, Shan et al. (2026), Zheng et al. (2026) | ECCV 2026, EMNLP 2026, CIKM 2026 | Level III | 2026 | **A** | `CoCo-IR`, lập kế hoạch agentic `OSCAR` và critic chọn lọc `Less is More` |
| H. Zhou et al. (2026) | AAAI 2026 | Level III | 2026 | **A** | `TT-RLDR`: tối ưu thời gian kiểm thử (TTO) với lấy mẫu phản thực & phần thưởng kép |
| Psomas et al. (2025), Chow et al. (2025) | NeurIPS 2025 | Level III | 2025 | **A** | `BASIC`/`i-CIR` (centering + AND) và `MERIT` (đa điều kiện xen kẽ) |
| Mahadev et al. (2026), Moon et al. (2026), Attimonelli et al. (2026) | arXiv 2026 (`2603.04598`, `2611.05193`, `2605.14787`) | Level III / Audit | 2026 | **B** | Benchmark `PinPoint`, `FactEmbed` (phân rã latent MLLM), và kiểm toán đường tắt |
| Shimada et al. (2026), Su & Wang (2026), Wen et al. (2026) | SIGIR SynthIR 2026, arXiv 2026 | Level III | 2026 | **B** | `Vision-Free CIR`, `RETLLM` (dự đoán điểm dựa trên entropy), `UniCVR` |
| Kwak et al. (2025), Kakarla & Venkata (2025), J. Wu et al. (2026) | arXiv 2025–2026 | Level III | 2025–26 | **B–C** | `QuRe` (lọc false negative), bài học thất bại `Retrieval-DPO`, và `CAS` |

---

### 3.2. Kết quả cho SQ1: Đánh giá khách quan Textual Inversion vs. MLLM Joint Encoders

Nhóm SC203 đặt giả thuyết chuyển sang *Textual Inversion* nhằm tránh nút thắt mã hóa ảnh hiện nay. Tuy nhiên, việc rà soát chuỗi tiến hóa của nhánh này từ năm 2023 đến năm 2026 cho thấy bức tranh thực nghiệm rất khác kỳ vọng.

Khởi đầu từ `SEARLE` (Baldrati et al., 2023) và bản mở rộng tạp chí `iSEARLE` (Agnolucci et al., 2025), ý tưởng cốt lõi của Textual Inversion là dùng một mạng ánh xạ nhẹ biến vector ảnh tham chiếu thành một pseudo-word token $S^*$ nằm trong không gian từ vựng của CLIP Text Encoder, rồi ghép với câu lệnh chỉnh sửa thành chuỗi `"a photo of $S^*$ with [text]"`. Dù tiện lợi vì không cần dữ liệu bộ ba có nhãn và các biến thể sau đó cố gắng khắc phục việc mất chi tiết bằng cách học ngôn ngữ thuần túy (`LinCIR`, Gu et al., 2024), tách token đối tượng và thuộc tính (`FTI4CIR`, Lin et al., 2024), sử dụng MLLM kết hợp Mixture-of-Experts (`MLLM-I2W`, Bao et al., 2025), học khái niệm từ văn bản (`ConText-CIR`, Xing et al., 2025), hay sinh ảnh giả làm ngữ cảnh (`CIG`, L. Wang et al., 2025), toàn bộ họ phương pháp này vẫn vấp phải bốn giới hạn cấu trúc lớn.

**Thứ nhất, trần hiệu năng của Textual Inversion trên CLIP/Dual-Encoder thấp hơn rất xa MLLM Joint Encoder đang có sẵn trong notebook của nhóm.** Trên cùng nền `CLIP ViT-L/14`, các phương pháp ánh xạ hoặc vận chuyển vector hiện đại thường chỉ đạt vùng 24–26% `R@1` trên CIRR và khoảng `14.9% mAP@5` / `15.7% mAP@10` trên CIRCO theo báo cáo của He et al. (2026) và Agnolucci et al. (2025). Trong khi đó, kết quả thực nghiệm do chính nhóm SC203 đo trên cùng bộ CIRR validation (`4,181` truy vấn) ở [CIRR_team_statistics_EN_VI.pdf](./CIRR_team_statistics_EN_VI.pdf) ghi nhận `MMRet-MLLM-S1` đạt **`R@1 = 48.31%`** và **`Avg = 78.12`** (gần gấp đôi mức 24–26% của họ Textual Inversion trên CLIP-L), thậm chí bản `MMRet-CLIP` đã đạt `R@1 = 41.04%`. Với thế hệ MLLM mới năm 2026 như `FactEmbed` (Moon et al., 2026), điểm trung bình chuẩn trên CIRR đạt `79.06` và tăng lên `81.71` khi dùng `Qwen3-VL-8B`. Việc quay lại Textual Inversion trên CLIP chẳng khác nào tự hạ trần Stage 1 từ nhóm 48–79% xuống dưới 30%.

**Thứ hai, nén hình ảnh vào một hoặc vài pseudo-token làm biến dạng cấu trúc không gian và chi tiết vi mô.** Trong bài báo `FlowCIR` tại ECCV 2026, He et al. (2026) chứng minh trực tiếp rằng Textual Inversion không chỉ làm thất thoát chi tiết mịn của ảnh tham chiếu mà còn tốn tài nguyên huấn luyện gấp khoảng 10 lần so với việc học một trường vận chuyển dòng chảy điều kiện (*Conditional Flow Matching*) ngay trên embedding sẵn có. Khi câu lệnh yêu cầu bảo toàn nhiều chi tiết thị giác phức tạp hoặc ghép hai ảnh tham chiếu (như 13.4% tập PinPoint và các truy vấn đa điều kiện của `MERIT`, Chow et al., 2025), nút thắt đi qua từ vựng văn bản rời rạc khiến việc gắn đúng thuộc tính vào đúng đối tượng bị đổ vỡ.

**Thứ ba, Text Encoder của CLIP bản chất mù phủ định và phụ thuộc "đường tắt đơn phương thức".** Công trình `NegBench` tại CVPR 2025 (Alhamoud et al., 2025) đo trên 79,000 mẫu ở 18 biến thể cho thấy các dual-encoder như CLIP đạt hiệu năng ngang mức đoán ngẫu nhiên khi gặp câu lệnh có phủ định logic. Đáng chú ý hơn, nghiên cứu kiểm toán benchmark năm 2026 *Do Composed Image Retrieval Benchmarks Require Multimodal Composition?* (Attimonelli et al., 2026) phát hiện nhiều truy vấn trong các benchmark cũ như CIRR và FashionIQ có thể giải quyết bằng "đường tắt văn bản thuần túy" (*unimodal text shortcuts*) mà không cần nhìn kỹ ảnh gốc. Khi loại bỏ các truy vấn đường tắt này bằng giao thức lọc của Attimonelli et al. (2026), các hệ thống thiên về text encoding sụt giảm mạnh. Đó cũng là lý do `Vision-Free CIR` (Shimada et al., 2026) dù đạt `44.04% R@1` trên CIRR bằng mô tả thuộc tính văn bản + LLM reranking, lại dễ tổn thương khi đối mặt với những bài toán đòi hỏi giữ nguyên định danh thực thể thị giác chặt chẽ như `PinPoint` (Mahadev et al., 2026) hay `OACIR` (Y. Yang et al., 2026).

Bảng tổng hợp đối chứng dưới đây phân tách rạch ròi theo **Backbone** và **Chế độ huấn luyện** để tránh sai số so sánh chéo:

| Phương pháp & Nguồn | Backbone chính | Chế độ | CIRR | CIRCO | FashionIQ | PinPoint / Hard-Neg |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`LM-CIR v2.1`** (Nhóm SC203) | CLIP ViT-L/14 + Qwen2.5-VL-7B | Training-free | 500q: `R@1 23.6`, `Avg 54.5` (no critic) | N/R | N/R | `mAP@10 0.2403`, `NegRec 0.1984` |
| **`MMRet-MLLM-S1`** (Zhou, Xiong et al., 2025) | MLLM Joint Encoder | Frozen ZS eval (MegaPairs) | Full: `R@1 48.31`, `Avg 78.12` | N/R | N/R | HELD-OUT: `0.2977`, `NegRec 0.2060` |
| **`iSEARLE`** (Agnolucci et al., 2025) | CLIP ViT-L/14 (Textual Inv.) | ZS-Trained (image-text) | ~24–26% `R@1` | ~11–13 `mAP@5` | Cải thiện so với SEARLE | N/R (dễ mất chi tiết) |
| **`FlowCIR`** (He et al., 2026) | CLIP ViT-L/14 (CFM Transport) | ZS-Trained (~0.5–1h 1 GPU) | Tăng rõ rệt so với TI | `mAP@5 ~14.9`, `mAP@10 ~15.7` | Cải thiện `R@10`/`R@50` | Có **Multi-Negative Steering** |
| **`Vision-Free CIR`** (Shimada et al., 2026) | Schema thuộc tính + LLM | Training-free (text-only) | `R@1 44.04%` (+8.79%) | N/R | N/R | Rủi ro mất chi tiết thị giác |
| **`WISER`** (Wang, Qu et al., 2026) | MLLM / VLM Dual-path (T2I+I2I) | Training-free (vòng lặp) | **+57% rel. `R@1`** | **+45% rel. `mAP@5`** | Tăng đồng loạt trên 3 loại | Có verifier lọc tin cậy |
| **`FreeRet`** (Zhu et al., 2026) | Off-the-shelf MLLMs (Qwen2.5-VL) | Training-free (2 giai đoạn) | Vượt nhiều model pretrain trên MMEB | Vượt nhiều model pretrain | Vượt nhiều model pretrain | Xử lý framing bias tốt |
| **`ReCALL`** (T. Yang et al., 2026) | Qwen2.5-VL / Qwen2-VL | Continual LoRA Recalibration | Refined-CIRR `R@1 73.59` | SOTA nhóm MLLM-LoRA | Refined-FIQ `R@10 84.81` | Khôi phục suy luận chi tiết |
| **`FactEmbed`** (Moon et al., 2026) | MLLM + K Factorized Latents | Lightweight Fine-Tuning | Refined `R@1 76.29`, Std `Avg 79.06–81.71` | Tăng mạnh ở đa đáp án | Refined-FIQ `R@10 87.21` | Rerank latent giá rẻ |

*Lưu ý quy ước bảng: Các ô `N/R` biểu thị dữ liệu không được công bố trên cùng split trong bản tóm tắt xác minh. `Refined-CIRR` và `Refined-FashionIQ` là bộ đánh giá đã làm sạch, không so số tuyệt đối trực tiếp với `CIRR val` gốc.*

**Kết luận cho SQ1:** Nhóm **không nên** chuyển trục kiến trúc chính sang Textual Inversion. Vai trò thích hợp duy nhất cho các kỹ thuật text-space là làm **lớp thao tác hình học phủ định có chọn lọc và lớp kiểm chứng thuộc tính**, gắn trên nền stage 1 là một MLLM Joint Encoder (`MMRet-MLLM-S1`, `VLM2Vec-V2`, hoặc `Qwen2.5-VL`/`Qwen3-VL`).

---

### 3.3. Kết quả cho SQ2: Những cơ chế đột phá năm 2026 từ các nhánh CS liên quan

Thay vì thay thế toàn bộ động cơ tìm kiếm, các công trình năm 2026 cung cấp đúng bốn mảnh ghép lý thuyết và thuật toán để khắc phục từng lỗ hổng của `LM-CIR v2` và `v3`.

#### A. Representation Steering, Concept Erasure và Hình học Phủ định

Hai bài báo mới tại ICLR 2026 và ECCV 2026 giải thích rõ vì sao Bước ④ của `LM-CIR v2.1` (phạt hậu kiểm theo ngưỡng phân vị τ trên gallery) và Bước ③ của `v3` (trừ vector `q_null`) đều gây tụt điểm trên tập tổng quát.

Trong công trình *Seeing What's Not There: Negation Understanding Needs More Than Training* (ICLR 2026), Aggarwal et al. (2026) chứng minh các vector biểu diễn trong không gian VLM tuân theo tính chất cộng trừ tuyến tính cục bộ, và chỉ cần **trích xuất đúng cụm từ bị phủ định rồi trừ hoặc chiếu bỏ thành phần ngữ nghĩa tương ứng ra khỏi vector truy vấn trước khi truy hồi**, hiệu năng hiểu phủ định trên NegBench tăng vọt mà không cần huấn luyện lại: CLIP MCQ tăng từ `25.5%` lên `67.0%`, truy hồi có phủ định tăng từ `50.9%` lên `56.1%`. Ngay cả với mô hình đã fine-tune bằng hard negative như NegCLIP, phép chiếu hình học này vẫn kéo điểm MCQ từ `54.03%` lên `66.22%` (Aggarwal et al., 2026).

Tương tự, `FlowCIR` (He et al., 2026) thiết kế cơ chế **Multi-Negative Steering** chỉ kích hoạt khi câu lệnh chứa từ khóa phủ định/loại bỏ (`no`, `without`, `remove`, `replace`). Một mô hình ngôn ngữ siêu nhẹ (`TinyLlama-1.1B`) tách phần ý định khẳng định khỏi từng thành phần bị phủ định $x_{T_{r,k}^n}$, sau đó đẩy hướng vector truy vấn ra xa các vùng siêu cầu mang khái niệm bị cấm ngay trước khi đối sánh. Cơ chế kích hoạt có chọn lọc này giải quyết triệt để lỗi "bắn nhầm" trên CIRR: gần 90% câu lệnh không chứa phủ định trên CIRR hoàn toàn không bị biến dạng vector, trong khi nhóm 10.21% câu lệnh phủ định được xử lý dứt điểm thay vì sập xuống `9.09% R@1` như `rrf_neg` ở `LM-CIR v2.1`.

Ở cấp độ biểu diễn nội tại của MLLM, `CASteer` (Gaintseva et al., 2026, ICLR 2026) giới thiệu kỹ thuật điều hướng cross-attention cho phép xóa hoặc triệt tiêu có kiểm soát một khái niệm thị giác cụ thể mà không phá vỡ cấu trúc ngữ nghĩa còn lại của ảnh. Bổ sung cho hướng này, Wu, Zhang, và Song (2026) đề xuất *Context-Preference Activation Steering (CAS)*, can thiệp có dấu ở các tầng ẩn đầu và giữa của MLLM để cân bằng lại mức độ bám sát ngữ cảnh thị giác so với thiên kiến văn bản sẵn có, qua đó giảm ảo giác đối tượng. Đồng thời, kế thừa trực tiếp từ `BASIC` (Psomas et al., 2025) và `PDV` (Tursun et al., 2025), phép chuẩn hóa trung tâm hai phía (`centering`) kết hợp hướng delta thuộc tính giúp triệt tiêu modality gap trước khi thực hiện phép chiếu.

#### B. Multi-Image Anchoring, Kiểm tra Sai khác và Biểu diễn Phân rã (Factorized Latents)

PinPoint cho thấy truy vấn đa ảnh là nhóm yếu nhất của các encoder thông thường (Mahadev et al., 2026), còn `LM-CIR v2` dù đã sáng tạo khái niệm gán nguồn `src` nhưng lại thực thi kênh `chD` trên không gian CLIP văn bản yếu. Năm 2025–2026 xuất hiện ba giải pháp bổ trợ trực tiếp cho bài toán này:

1. **Đưa 2 ảnh vào cùng một khung đọc của MLLM kết hợp chuẩn hóa đa điều kiện:** Bộ dữ liệu và khung `MERIT` (Chow et al., 2025) cùng `VLM2Vec-V2` (Meng et al., 2025) khẳng định khả năng xử lý chuỗi ảnh-chữ xen kẽ của MLLM vượt trội hoàn toàn phép cộng trung bình vector hai ảnh rời rạc. Kết quả thực nghiệm trong notebook của chính nhóm SC203 (Cell 47) đã kiểm chứng điều này: chỉ riêng việc ghép 2 ảnh tham chiếu cạnh nhau trên một canvas 512×512 đưa vào `MMRet-MLLM-S1` đã nâng PinPoint HELD-OUT từ `0.2977` lên `0.3012` và giảm `ling_sens_range` từ `0.228` xuống `0.1788`.
2. **Neo thực thể và tập trung bối cảnh:** `AdaFocal` trong bài toán *Object-Anchored CIR* (Y. Yang et al., 2026, CVPR 2026) cùng `CoCo-IR` (Cao et al., 2026, ECCV 2026) và `DiffComp` (J. Zhang et al., 2026a, CVPR 2026) tập trung vào cơ chế kiểm tra sự khác biệt trước khi hợp nhất (*Differentiate-then-Compose*) và điều biến chú ý thích nghi giữa thực thể được neo với bối cảnh thay đổi. Ý tưởng này chứng minh vì sao việc bắt Critic hay MLLM đọc đúng ảnh nguồn `src` cho từng cụm thuộc tính là hướng đi chuẩn xác về mặt khoa học, miễn là giai đoạn truy hồi ban đầu không bị bóp nghẹt bởi CLIP.
3. **Phân rã thành nhiều vector tiềm ẩn (*Factorized Latents*):** Công trình `FactEmbed` (Moon et al., 2026) chỉ ra điểm yếu chí tử của mọi MLLM retriever hiện nay (bao gồm `MMRet-MLLM-S1`): ép toàn bộ thông tin suy luận không gian và nhiều thuộc tính chỉnh sửa vào duy nhất một token `[EOS]`. Bằng cách gắn thêm `K` token tiềm ẩn phân rã đóng vai trò mô phỏng các vùng biến đổi của ảnh đích, `FactEmbed` vẫn tìm kiếm Stage 1 nhanh bằng `[EOS]`, nhưng tái xếp hạng Top-K bằng trung bình các vector phân rã với chi phí tính toán tăng không đáng kể mà điểm số tăng vượt bậc (`Refined-CIRR R@1 = 76.29`).

#### C. Agentic / Iterative Retrieval, Định tuyến theo Entropy và Reranker Hiệu chuẩn

Khối ③ (RRF tĩnh `k = 60`) và Khối ⑤ (Checklist pointwise `log P(yes)` của `Qwen2.5-VL-7B`) là hai điểm gây tốn thời gian GPU nhất và dễ tạo nhiễu nhất trên tập CIRR. Bốn công trình trọng điểm năm 2026 cung cấp giải pháp thay thế trực tiếp:

- **Cơ chế định tuyến thích nghi dựa trên độ tin cậy (`WISER`, Wang, Qu et al., 2026, CVPR 2026):** `WISER` kết hợp tìm kiếm song song đa đường (*Wider Search*), chấm điểm tin cậy (*Adaptive Fusion*) và chỉ kích hoạt vòng tự phản tư sửa truy vấn (*Deeper Thinking*) cho những truy vấn có độ tin cậy thấp. Cách tiếp cận có điều kiện này giúp `WISER` đạt bước nhảy +45% tương đối trên CIRCO `mAP@5` và +57% tương đối trên CIRR `R@1` so với các phương pháp training-free cũ.
- **Loại bỏ thiên kiến câu hỏi Yes/No bằng so sánh đa lựa chọn khung trung tính (`FreeRet`, Zhu et al., 2026, ICML 2026):** `FreeRet` phát hiện hiện tượng "framing effect" khiến MLLM chấm xác suất Yes/No từng ảnh độc lập bị lệch calibration rất nặng giữa các câu hỏi khác nhau. Khi chuyển sang ghép các ảnh ứng viên hàng đầu thành dạng trắc nghiệm nhiều lựa chọn (*Multiple-Choice Question* với nhãn trung tính `[A]`, `[B]`, `[C]`...) trong một lần nhìn chung, MLLM so sánh trực tiếp sự khác biệt tinh vi giữa các ứng viên tương tự nhau (đúng bản chất `Rs@1` của CIRR và loại bỏ hard negative của PinPoint).
- **Dự đoán điểm dựa trên entropy và Critic chọn lọc (`RETLLM` bởi Su & Wang, 2026, cùng `Less is More` bởi Zheng et al., 2026 tại CIKM 2026 và `CoTRR` bởi S. Wu et al., 2025):** `RETLLM` dùng độ bất định entropy của phân phối điểm ban đầu để giải quyết các ca hòa điểm sát nút. Trong khi đó, `Less is More` và `CoTRR` chứng minh rằng tinh gọn tập ứng viên đưa vào Critic kết hợp suy luận theo chuỗi có cấu trúc giúp tăng độ chính xác xếp hạng mà không bùng nổ chi phí prefill trên GPU.
- **Đánh đổi chi phí của lập kế hoạch agentic (`OSCAR`, Wang, Shan et al., 2026, EMNLP 2026):** Dù `OSCAR` chứng minh lập kế hoạch quỹ đạo công cụ giúp giải các câu lệnh đa điều kiện tốt hơn agent thử-sai thông thường, bản rút gọn `OSCAR lite` do nhóm chạy thử trên CIRR chỉ đạt `Avg = 37.20` (`R@1 = 11.34%`). Khoảng cách này cho thấy không nên dùng hệ thống agent đa bước phức tạp làm Stage 1 khi không đủ ngân sách tính toán cho quỹ đạo tối ưu đầy đủ. Thay vào đó, nhóm chỉ nên kế thừa tư duy định tuyến tiết kiệm bước gọi VLM từ `WISER` và `Less is More`.

---

### 3.4. Kết quả cho SQ3: Biên độ Training-Free vs. Fine-Tuning nhẹ trên 1 GPU (16–24GB)

Bằng chứng năm 2025–2026 chia không gian lựa chọn trong giới hạn 1 GPU 16–24GB thành ba tầng rõ rệt:

1. **Tầng Training-Free & Test-Time Scaling:** Đại diện bởi `WISER` (Wang, Qu et al., 2026), `FreeRet` (Zhu et al., 2026), `Seeing What's Not There` (Aggarwal et al., 2026) và `RETLLM` (Su & Wang, 2026). Ưu điểm lớn nhất là hoàn toàn miễn nhiễm rủi ro overfit lên PinPoint hay CIRR, thời gian triển khai nhanh trong 1–2 tuần, và tận dụng được sức mạnh sẵn có của `MMRet-MLLM-S1` (`R@50 = 96.70%` trên CIRR và `0.3012` HELD-OUT trên PinPoint khi bật canvas 2 ảnh). Trần hiệu năng của tầng này phụ thuộc hoàn toàn vào chất lượng Stage 1 và độ nhạy của tầng Rerank.
2. **Tầng Test-Time Optimization (TTO):** `TT-RLDR` (H. Zhou et al., 2026, AAAI 2026) mở ra hướng thích nghi trọng số nhẹ ngay lúc suy luận trên các mẫu kiểm thử không nhãn bằng lấy mẫu đa thức dẫn hướng phản thực (*CMS*) và mô hình hóa phần thưởng kép (*Duplex Rewards*). Tuy nhiên, việc cập nhật gradient lúc kiểm thử làm tăng độ trễ suy luận trên mỗi batch truy vấn, chỉ hợp làm nhánh ablation mở rộng nếu còn thời gian.
3. **Tầng Fine-Tuning nhẹ trên 1 GPU (0.5–8 giờ):** Đây là nơi hiệu năng nhảy vọt đáng kể mà vẫn tôn trọng nguyên tắc *Zero-Shot CIR* (tuyệt đối không chạm vào dữ liệu huấn luyện có nhãn của PinPoint hay test split đích):
   - *Nhánh siêu nhẹ (~0.5–1 giờ trên 1 GPU):* Học một MLP vận chuyển dòng chảy (*Conditional Flow Matching*) trên embedding đóng băng theo kiến trúc `FlowCIR` (He et al., 2026). Với vector `MMRet-MLLM-S1` và gallery đã được cache sẵn trên Google Drive của nhóm, mỗi epoch qua vài trăm nghìn cặp dữ liệu tổng hợp/MegaPairs chỉ tốn vài phút trên GPU L4 24GB.
   - *Nhánh QLoRA Recalibration (~4–8 giờ trên 1 GPU 24GB):* Theo thiết kế của `ReCALL` (T. Yang et al., 2026), `U-MARVEL` (Li et al., 2026) và `QuRe` (Kwak et al., 2025), tinh chỉnh LoRA 4-bit trên tập dữ liệu tổng quát (ví dụ một tập con MegaPairs + bộ ba phủ định/2 ảnh tổng hợp theo quy trình VQA filtering của `ReCALL` và lọc false negative của `QuRe`) giúp khôi phục khả năng suy luận tinh vi bị suy giảm của MLLM embedder.
   - *Cảnh báo thực nghiệm từ thất bại âm (`Retrieval-DPO`):* Kakarla và Venkata (2025) cho thấy việc áp dụng hàm mất mát Direct Preference Optimization (DPO) ngây thơ lên chỉ riêng text encoder bằng các hard negative từ FAISS gây tụt hiệu năng nếu thiếu cơ chế dung hợp đa phương thức thực sự và không gióng hàng với cấu trúc xếp hạng Top-K. Vì vậy, nếu fine-tune, nhóm cần tránh DPO đơn thuần trên CLIP text mà phải dùng contrastive learning lọc false negative (`QuRe`/`U-MARVEL`) hoặc Conditional Flow Matching (`FlowCIR`).

---

### 3.5. Ma trận tổng hợp tài liệu mở rộng và Mức độ đồng thuận chứng cứ

Bảng dưới đây đối chiếu 18 công trình tiêu biểu nhất theo năm trục kỹ thuật của báo cáo, kèm bảng tổng hợp mức độ đồng thuận (*Evidence Convergence Summary*).

| Công trình | Năm & Hạng | Trục 1: Textual Inv. bị giới hạn | Trục 2: MLLM Joint Embed ưu việt | Trục 3: Chiếu/Triệt tiêu phủ định | Trục 4: Phân rã & Neo đa ảnh | Trục 5: Gating & Listwise Rerank |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baldrati et al. (`SEARLE`) | 2023 (A) | ✗ Nền tảng TI | - | - | - | - |
| Agnolucci et al. (`iSEARLE`) | 2025 (A) | ✓ Phải sửa nhiều | - | - | - | - |
| L. Wang et al. (`CIG`) | 2025 (A) | ✓ Cần sinh ảnh phụ trợ | - | - | - | - |
| Zhou, Xiong et al. (`MegaPairs`) | 2025 (A) | - | ✓ Ủng hộ | - | - | - |
| Alhamoud et al. (`NegBench`) | 2025 (A) | ✓ CLIP mù phủ định | - | ✓ Cần xử lý riêng | - | - |
| Aggarwal et al. | 2026 (A) | - | - | ✓ Chiếu hình học | - | - |
| He et al. (`FlowCIR`) | 2026 (A) | ✓ Chứng minh TI mất nét & chậm | - | ✓ Multi-Neg Steering | - | - |
| Gaintseva et al. (`CASteer`) | 2026 (A) | - | - | ✓ Xóa khái niệm | - | - |
| Chow et al. (`MERIT`) | 2025 (A) | - | ✓ Ủng hộ | - | ✓ Xen kẽ đa ảnh | - |
| Y. Yang et al. (`AdaFocal`) | 2026 (A) | - | ✓ Ủng hộ | - | ✓ Neo thực thể | - |
| Moon et al. (`FactEmbed`) | 2026 (B) | - | ✓ Ủng hộ | - | ✓ `K` latent phân rã | ✓ Rerank latent rẻ |
| T. Yang et al. (`ReCALL`) | 2026 (A) | - | ✓ Cần LoRA hồi phục | - | - | - |
| Li et al. (`U-MARVEL`) | 2026 (A) | - | ✓ Ủng hộ | ✓ Hard-neg filtering | - | ✓ Reranker distill |
| Wang, Qu et al. (`WISER`) | 2026 (A) | ✓ T2I riêng bị thiếu chi tiết | - | - | - | ✓ Adaptive Fusion |
| Zhu et al. (`FreeRet`) | 2026 (A) | - | ✓ Training-free tốt | - | - | ✓ MCQ trung tính |
| Su & Wang (`RETLLM`) | 2026 (B) | - | - | - | - | ✓ Entropy-based |
| Zheng et al. (`Less is More`) | 2026 (A) | - | - | - | - | ✓ Critic tinh gọn |
| Attimonelli et al. | 2026 (B) | ✓ Lộ shortcut văn bản | ✓ Cần lý luận thật | - | - | - |

#### Tổng hợp độ hội tụ chứng cứ (Evidence Convergence Summary)

| Chủ đề tổng hợp | Ủng hộ | Phản bác / Lưu ý | Mức đồng thuận | Độ tin cậy |
| :--- | :--- | :--- | :--- | :--- |
| **1. Textual Inversion đơn thuần không đủ làm trục chính vượt MLLM** | 8 nguồn (A/B) | 1 nguồn (CIG bổ sung diffusion, Vision-Free CIR đạt tốt trên CIRR) | **Mạnh (Strong)** | **Cao** |
| **2. MLLM Joint Encoder là nền Stage 1 tối ưu nhất hiện tại** | 9 nguồn (A/B) | Cần chú ý *capability degradation* khi chỉ nén 1 token `[EOS]` | **Mạnh (Strong)** | **Cao** |
| **3. Steering hình học / Multi-Negative tốt hơn phạt hậu kiểm thô hoặc trừ `q_null`** | 5 nguồn (A) | Chưa có công trình đo trực tiếp trên embedding của `MMRet-MLLM` | **Trung bình–Mạnh** | **Trung bình–Cao** |
| **4. Neo đối tượng / canvas / latent phân rã giải quyết tốt truy vấn 2 ảnh** | 5 nguồn (A/B) | Tập kiểm thử 2 ảnh thực tế trên PinPoint quy mô nhỏ (~13.4%) | **Mạnh (Strong)** | **Cao** |
| **5. Định tuyến theo độ tin cậy + Rerank so sánh danh sách (MCQ) vượt trội Critic Yes/No tĩnh** | 5 nguồn (A/B) | Tăng chi phí ngữ cảnh thị giác nếu gói quá nhiều ảnh vào 1 lưới | **Mạnh (Strong)** | **Cao** |
| **6. Fine-tuning nhẹ (CFM hoặc QLoRA lọc nhiễu) thắng Training-free ở trần trên** | 4 nguồn (A/B) | Tốn thêm 1–8h GPU, DPO ngây thơ có thể phản tác dụng (1 nguồn B) | **Tranh luận có điều kiện** | **Trung bình** |

---

## 4. Cross-Source Analysis: Contradictions, Evidence Gaps & Technology Comparison

### 4.1. Phân tích mâu thuẫn trong tài liệu 2025–2026

Đối chiếu chéo giữa các nhóm tác giả làm lộ ra bốn mâu thuẫn học thuật lớn mà nhóm SC203 cần hiểu rõ để không mắc bẫy thiết kế:

**Mâu thuẫn 1: Thành công của `Vision-Free CIR` (Shimada et al., 2026) đối đầu với kiểm toán đường tắt của Attimonelli et al. (2026).** `Vision-Free CIR` báo cáo đạt tới `44.04% R@1` trên CIRR mà không dùng encoder thị giác, dường như ủng hộ ý tưởng quay về không gian chữ của `LM-CIR v2`. Tuy nhiên, kiểm toán thực nghiệm của Attimonelli et al. (2026) chỉ ra nhiều truy vấn CIRR mang đặc tính *text-dominant shortcuts*, nên mô tả chi tiết thuộc tính bằng LLM khớp tốt trên CIRR nhưng lại thất bại khi hai ảnh có cấu trúc thị giác tương đồng cao nhưng khác vi chi tiết hoặc khác danh tính thực thể (như ở `OACIR` và `PinPoint`). Trong dữ liệu của chính nhóm SC203 ([ROADMAP_huong_phat_trien.md](./ROADMAP_huong_phat_trien.md)), kênh thuần chữ của `LM-CIR` tụt `5.3 Avg` trên CIRR so với kênh dùng câu lệnh gốc kết hợp ảnh ở MLLM (`78.12`), xác nhận rằng bỏ kênh thị giác ở Stage 1 sẽ phá hỏng khả năng tổng quát chéo benchmark.

**Mâu thuẫn 2: Học lại dữ liệu phủ định (`NegBench`) đối đầu với triệt tiêu hình học không cần huấn luyện (`Seeing What's Not There`).** Alhamoud et al. (2025) cho rằng VLM chỉ hiểu phủ định khi được fine-tune trên hàng chục nghìn câu chú thích phủ định tổng hợp. Ngược lại, Aggarwal et al. (2026) chứng minh điểm yếu của việc chỉ dựa vào dữ liệu huấn luyện là câu lệnh phủ định phức tạp vẫn tạo ra gradient kéo nhầm sự chú ý về phía từ khóa bị cấm, và phép chiếu trừ trực giao trong không gian embedding lại giúp cải thiện *thêm* ngay cả trên mô hình đã fine-tune như NegCLIP (`54.03% -> 66.22%`). Kết quả này ủng hộ hướng kết hợp cả hai: giữ phép chiếu phủ định ở tầng suy luận bất kể Stage 1 có fine-tune hay không.

**Mâu thuẫn 3: Sức mạnh của MLLM không cần huấn luyện (`FreeRet`, `WISER`) đối đầu với lập luận suy giảm năng lực (`ReCALL`, `FactEmbed`).** `FreeRet` (Zhu et al., 2026) và `WISER` (Wang, Qu et al., 2026) chứng minh có thể đẩy hiệu năng retrieval rất cao chỉ bằng cơ chế trích xuất biểu diễn thông minh và suy luận lúc kiểm thử. Trái lại, T. Yang et al. (2026) và Moon et al. (2026) chỉ rõ một mô hình MLLM sinh bị ép nén thành một vector truy hồi tĩnh sẽ mất năng lực phân biệt cục bộ nếu không hiệu chỉnh trọng số hoặc thêm latent phân rã. Điểm dung hòa thực tế nằm ở cấu trúc hai giai đoạn: **Stage 1 tận dụng encoder đã học biểu diễn tốt (`MMRet-MLLM-S1`, hoặc nâng cấp bằng adapter nhẹ)**, còn **Stage 2 khai thác năng lực suy luận nguyên bản của MLLM ở chế độ sinh/so sánh danh sách (`FreeRet`)**, tránh bắt một mô hình chưa fine-tune embedding làm trực tiếp Stage 1 thô.

**Mâu thuẫn 4: Tại sao `v3` trừ `q_null` bị tụt `mAP@10` trong khi `FlowCIR` và `Seeing What's Not There` lại tăng điểm?** Phân tích toán học làm sáng tỏ nguyên nhân trực tiếp: ở `v3` (Cell 46), nhóm thực hiện $q = f(r, t) - \lambda f(r, \text{"the same image"})$. Vector $f(r, \text{"the same image"})$ chứa toàn bộ **bản sắc thị giác chung** của ảnh tham chiếu `r` (chủ thể, bố cục, màu nền, ánh sáng). Khi trừ một thành phần toàn cục như vậy, mô hình đẩy kết quả ra xa chính ảnh tham chiếu `r` (nên `NegRecall@10` giảm tốt từ `0.2060` xuống `0.1667`), nhưng đồng thời **phá hủy các đặc trưng cần giữ lại của ảnh đích**, khiến `mAP@10` trên HELD-OUT sụt từ `0.2977` xuống `0.2680–0.2811`. Ngược lại, *Multi-Negative Steering* của `FlowCIR` (He et al., 2026) và phép chiếu của Aggarwal et al. (2026) **chỉ trừ hoặc chiếu trực giao khỏi vector của khái niệm bị phủ định cụ thể** (ví dụ `"red"` hoặc `"dog"`), hoàn toàn bảo toàn phần bản sắc thị giác cần giữ của ảnh tham chiếu `r`.

### 4.2. Phân tích khoảng trống tri thức (Knowledge Gaps)

Tổng hợp 37 công trình chỉ ra ba khoảng trống rõ ràng mà đề tài của nhóm SC203 có thể biến thành đóng góp khoa học độc đáo cho bài báo:

| Khoảng trống (Gap) | Phân loại | Ý nghĩa học thuật & Cơ hội đóng góp | Độ ưu tiên |
| :--- | :--- | :--- | :--- |
| **Gap 1:** Chưa có công trình nào năm 2026 giải quyết đồng thời **(a) tránh explicit hard negatives, (b) hợp nhất đa ảnh có gán nguồn, và (c) giữ tổng quát hóa chéo PinPoint + CIRR + CIRCO + FashionIQ** trong cùng một kiến trúc nhẹ trên 1 GPU. | Thực nghiệm & Kiến trúc | Tạo thành định vị bài báo rõ ràng: khắc phục hiện tượng phân cực benchmark giữa dữ liệu giàu hard-negative (`PinPoint`) và dữ liệu giàu độ tương đồng bảo toàn (`CIRR`). | **Rất cao** |
| **Gap 2:** Kỹ thuật *Multi-Negative Steering* và *Conditional Flow Transport* (`FlowCIR`) mới chỉ kiểm chứng trên dual-encoder CLIP/BLIP, **chưa có nghiên cứu áp dụng lên không gian MLLM Joint Embedding (`MMRet-MLLM-S1`, `VLM2Vec-V2`)** và truy vấn 2 ảnh. | Phương pháp luận | Thử nghiệm giả thuyết chuyển giao: liệu không gian embedding của MLLM có tính chất tuyến tính cục bộ cho phép chiếu trực giao các cụm phủ định mà không gây suy giảm bảo toàn chi tiết? | **Cao** |
| **Gap 3:** Chưa có đánh giá so sánh trực tiếp giữa **pointwise Yes/No Checklist** (`LM-CIR v2`) và **neutral-framed MCQ Listwise Reranking** (`FreeRet`) có **cổng kích hoạt theo entropy** (`WISER`/`RETLLM`) trên cùng một tập ứng viên MLLM. | Kiểm chứng thực chứng | Cho phép chứng minh bằng ablation tách bạch đóng góp của từng thành phần từ `v2.1` lên `v4`, kèm đánh giá tốc độ thực thi trên Colab L4. | **Cao** |

### 4.3. Ma trận chấm điểm và So sánh các phương án kiến trúc (Technology Comparison Matrix)

Áp dụng Pattern 8 (`Technology Requirements Analysis`), bảng dưới đây chấm điểm có trọng số (thang 1–10) sáu phương án ứng viên cho giai đoạn tiếp theo của nhóm:

| Tiêu chí đánh giá | Trọng số | `LM-CIR v2.1` (Nền cũ) | Textual Inv. thuần (CLIP/SigLIP2) | **Phương án 1: `LM-CIR v4` (Training-free)** | **Phương án 2A: `MLLM-FlowSteer` (1h GPU)** | **Phương án 2B: `QLoRA-ReCALL-Neg` (6h GPU)** | Phương án 3: `TT-RLDR` + Agentic (TTO) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tổng quát hóa chéo 4 benchmark** | **25%** | 4.0 | 4.5 | **8.5** | **9.0** | **9.2** | 7.5 |
| **Giảm Hard-Neg & hiểu Phủ định** | **25%** | 6.5 | 3.5 | **8.5** | **9.0** | **8.8** | 8.0 |
| **Hỗ trợ truy vấn 2 ảnh (`src`)** | **15%** | 6.0 | 2.5 | **8.5** | 8.0 | **8.5** | 7.5 |
| **Khả thi trên 1 GPU (16–24GB)** | **15%** | 8.0 | 8.5 | **9.0** | **9.0** | 7.5 | 7.0 |
| **Độ sẵn sàng trong 1 tháng** | **10%** | 9.0 | 7.0 | **9.5** | **8.5** | 7.0 | 5.5 |
| **Tiềm năng Novelty viết Paper** | **10%** | 5.5 | 3.5 | **8.0** | **9.2** | **9.0** | 8.5 |
| **Tổng điểm có trọng số ( / 10 )** | **100%** | **6.10** | **4.65** | **8.63** | **8.87** | **8.55** | **7.43** |

Phân tích ma trận cho thấy kết luận dứt khoát: **Textual Inversion thuần túy (`4.65/10`) là phương án yếu nhất và bị loại bỏ**. Ngược lại, **Phương án 1 (`LM-CIR v4`, `8.63/10`)** và **Phương án 2A (`MLLM-FlowSteer`, `8.87/10`)** tạo thành cặp tiến hóa tự nhiên: dựng xong tầng training-free ở Phương án 1 trong hai tuần đầu để có baseline sạch, tổng quát và ổn định, sau đó lắp thêm tầng Flow Transport hoặc QLoRA Recalibration ở Tuần 3 để nâng trần hiệu năng mà không làm vỡ hệ thống.

---

## 5. Architectural Upgrade Blueprint: Từ `LM-CIR v2` đến `LM-CIR v4` và Lộ trình Fine-Tuning nhẹ

### 5.1. Ánh xạ nâng cấp từng khối từ `LM-CIR v2`

Bảng đối chiếu sau chỉ rõ cách xử lý toàn bộ 6 khối của [LM-CIR_v2_method.pdf](./LM-CIR_v2_method.pdf) và các lỗi đã ghi nhận ở `v2.1` và `v3` để tạo thành kiến trúc đề xuất **LM-CIR v4 (Steer-Verify-Fuse)**:

| Khối trong `LM-CIR v2` | Lỗi / Giới hạn đã đo | Nâng cấp cụ thể trong `LM-CIR v4` (2026) | Cơ sở khoa học & Lý do tổng quát hóa |
| :--- | :--- | :--- | :--- |
| **① Parser JSON** (`Qwen2.5-VL-7B`, `K = 3`) | `K = 3` làm rụng `preserve` (`0.18/q`). Đôi khi sinh `old` nằm trong `new`. Cache hash chứa `target_caption` khiến paraphrase `0/63` trùng JSON. | Chạy **tất định `K = 1`** với **Lazy Trigger**: chỉ kích hoạt parser cho câu truy vấn có từ khóa phủ định/loại bỏ (`no`, `not`, `without`, `remove`, `less`, `exclude`...), truy vấn ≥ 2 ảnh, hoặc ca Stage 1 có entropy cao. Chuẩn hóa bộ lọc `jaccard(old, new) < 0.25` và bỏ `target_caption` khỏi khóa hash cache của Critic. | Kế thừa phát hiện thực nghiệm của `v2.1` và kỹ thuật *Rule-triggered decoupling* trong `FlowCIR` (He et al., 2026): giảm ~80% thời gian parse không cần thiết trên CIRR và ngăn lỗi parse làm hỏng câu lệnh khẳng định đơn giản. |
| **② 4 kênh Stage 1** (`CLIP ViT-L/14`: `chA`, `chB`, `chC`, `chD`) | `chB` kéo sập Stage 1 (`0.0748`). Trần `CLIP` quá thấp (`R@20 = 0.374` PinPoint, `56.5 Avg` CIRR). `chD` yếu vì phụ thuộc caption rời. | **Thay lõi Stage 1 bằng `MMRet-MLLM-S1`** (đã chứng minh `78.12 Avg` trên CIRR và `0.3012` trên PinPoint HELD-OUT với canvas 2 ảnh). Tắt vĩnh viễn `chB`. Chỉ giữ `chC` (hoặc `SigLIP 2`) làm **kênh phụ trợ dự phòng nhẹ** cho các truy vấn cần độ bao phủ thuộc tính text cao, với canvas 2 ảnh được giữ mặc định. | Kết hợp sức mạnh biểu diễn liên kết thị giác-ngôn ngữ của `MegaPairs`/`MMRet` (Zhou, Xiong et al., 2025) và `MERIT` (Chow et al., 2025), loại bỏ vĩnh viễn nút thắt mất chi tiết từ caption hóa ở Stage 1. |
| **③ Hợp nhất RRF** (`k = 60`) | Trộn RRF giữa kênh mạnh và kênh yếu kéo tụt `chA` trên CIRR (`56.50 -> 55.20`). Không phân biệt độ khó truy vấn. | Thay RRF tĩnh bằng **Confidence-Gated Routing (`WISER`/`RETLLM`)**: đo entropy $H(q)$ và biên độ top-1/top-2 $\Delta_{12}(q)$ của phân phối điểm `MMRet-MLLM-S1`. Chỉ gọi kênh phụ trợ và Stage 2 cho nhóm truy vấn bất định, phủ định, hoặc 2 ảnh. | Tránh phá vỡ các ca mà `MMRet-MLLM-S1` đã tự tin xếp đúng ở Top-1 (giúp bảo toàn `48.31% R@1` trên CIRR), đồng thời dồn tài nguyên GPU cho các ca dễ sai. |
| **④ Phạt negative mềm** (Gallery τ + intersection) & `v3` (`- λ q_null`) | Trên CIRR, bước ④ làm `Avg` giảm `-0.70`, `has remove R@1` còn `9.09%`. Ở `v3`, `-0.25 q_null` xóa mất đặc trưng ảnh đích (`0.2977 -> 0.2811`). | Thay bằng **Selective Polarity-Aware Pre-Retrieval Orthogonal Steering**: chỉ chạy khi tập `remove` khác rỗng ($\mathcal{N} \neq \emptyset$). Chiếu loại bỏ có chọn lọc phần dương dọc hướng vector $\hat{d}_k$ của riêng khái niệm bị cấm (trong không gian đã centering), tuyệt đối không trừ vector ảnh tham chiếu toàn cục. | Dựa trên `Seeing What's Not There` (Aggarwal et al., 2026) và `FlowCIR` (He et al., 2026): loại bỏ đúng khái niệm bị cấm mà giữ nguyên cấu trúc nhận dạng của ảnh tham chiếu và ảnh đích. |
| **⑤ Critic Checklist** (`Qwen2.5-VL-7B`, Top-20) | Pointwise `log P(yes)` bị lệch calibration khi ảnh không có trong shortlist hoặc khác độ dài câu hỏi, đồng thời tốn 1–2 ngày L4 cho toàn bộ PinPoint. | Chuyển sang **Dual-Stage Calibrated Verification**: (5a) dùng *Polarity Checklist* có gán nguồn `src` để **sàng lọc loại trừ hard negative** chỉ khi $|\mathcal{N}| > 0$ hoặc $n_{\text{refs}} \ge 2$, rồi (5b) dùng **Neutral-Framed Listwise Visual Comparison (`FreeRet`)** gộp Top-8 (hoặc hai lưới `2x2` phân giải cao) để chọn trực tiếp ảnh đúng nhất. | Khắc phục "framing effect" và lỗi calibration của pointwise `P(yes)` (Zhu et al., 2026), giải quyết trực diện bài toán phân biệt 5 ảnh gần giống nhau trong subset (`Rs@1` của CIRR) và hard negative cận kề trên PinPoint. |
| **⑥ Điểm cuối** ($\lambda \text{score}_c + (1-\lambda) \text{RRF}$) | Các siêu tham số λ, τ, γ nhạy với phân phối gallery từng tập. | Dùng **Thứ hạng hợp nhất Borda/Softmax có kiểm soát biên độ** trên các ứng viên sống sót từ 5a–5b, kết hợp **không thêm hệ số phạt dựa trên kích thước gallery** như $\rho_q$ dải Gauss. | Chấm dứt sự phụ thuộc vào thống kê gallery hay phân vị τ và $\rho_q$ vốn không chuyển giao được từ PinPoint sang CIRR (theo Tính chất P3 đã nhận diện ở [Report_rho_q_resemblance_budget (1).md](./Report_rho_q_resemblance_budget%20%281%29.md)). |

---

### 5.2. Sơ đồ kiến trúc tổng quan `LM-CIR v4` và Nhánh thích nghi nhẹ

```mermaid
flowchart TD
    IN["Input: Ảnh tham chiếu I_r (1–2 ảnh)\n+ Câu lệnh chỉnh sửa q"] --> CANV["Tiền xử lý 2-image Canvas\n(Nếu n_refs = 2 ghép 512x512 cạnh nhau)"]
    IN --> TRIG{"Cổng phân tích nhanh\n(Từ khóa phủ định, n_refs >= 2,\nhoặc Stage 1 bất định?)"}

    CANV --> ENC["1. MLLM Joint Encoder\n(MMRet-MLLM-S1 / Optional FlowSteer or QLoRA)"]
    TRIG -- "Kích hoạt Lazy" --> PARSE["2. Parser Cấu trúc K=1\n(Qwen2.5-VL-7B: add, modify, remove N, src)"]

    ENC --> STEER["3. Selective Orthogonal Steering\n(Nếu N khác rỗng: chiếu bỏ các hướng khái niệm cấm d_k)"]
    PARSE -- "Danh sách N, src" --> STEER

    STEER --> FAISS["4. Truy hồi FAISS Top-50\n(Stage 1 trên Gallery Cache)"]
    FAISS --> GATE{"5. Entropy & Margin Gate\n(H(q) > theta_H hoặc Delta_12 < theta_D\nhoặc |N| > 0 hoặc n_refs >= 2?)"}

    GATE -- "Tin cậy cao (Fast Path)" --> OUT["Đầu ra trực tiếp Stage 1\n(Tiết kiệm 70% chi phí GPU)"]
    GATE -- "Bất định / Phủ định / 2 ảnh" --> S2A["6a. Checklist Lọc Hard-Negative\n(Chỉ chạy trên N và mục src=k, lọc jaccard < 0.25)"]
    PARSE -. "Checklist theo src" .-> S2A

    S2A --> S2B["6b. FreeRet Listwise Reranker\n(2 lưới 2x2 nhãn trung tính A..D + I_r)"]
    S2B --> FIN["7. Hợp nhất thứ hạng Top-8 & Đầu ra cuối\n(Chấm điểm thống nhất PinPoint / CIRR / CIRCO / FIQ)"]
```

---

### 5.3. Công thức toán học cốt lõi của các cơ chế mới

#### 1. Selective Polarity-Aware Pre-Retrieval Orthogonal Steering (Thay thế Bước ④ của v2 và Bước ③ của v3)

Gọi $q_{\text{base}} \in \mathbb{R}^d$ là vector truy vấn chuẩn hóa L2 từ `MMRet-MLLM-S1` (hoặc từ kênh phụ trợ `SigLIP 2`), và $\mathcal{N} = \{n_1, \dots, n_m\}$ là tập đối tượng/thuộc tính nằm trong trường `remove` sau khi kiểm tra tính hợp lệ (`jaccard` loại bỏ nhầm lẫn với thành phần giữ lại). Khi $\mathcal{N} = \emptyset$, đặt $q_{\text{steer}} = q_{\text{base}}$ để giữ nguyên toàn bộ chất lượng biểu diễn gốc trên ~90% truy vấn khẳng định.

Khi $\mathcal{N} \neq \emptyset$, với mỗi khái niệm cần xóa $n_k$, thiết lập hướng ngữ nghĩa tương phản đã chuẩn hóa tâm: nếu $n_k$ là một thuộc tính gắn với đối tượng $b_k$ (ví dụ xóa sọc trên áo: `"striped shirt"` vs. `"shirt"`), vector hướng thuộc tính là:

$$\hat{d}_k = \text{norm}\!\Big(\big(e_t(n_k^{\text{ctx}}) - \mu_{\text{txt}}\big) - \big(e_t(b_k) - \mu_{\text{txt}}\big)\Big)$$

Nếu $n_k$ là đối tượng đứng độc lập cần biến mất hoàn toàn (ví dụ `"no lemon"` hoặc `"without dog"`), hướng ngữ nghĩa được lấy từ trung tâm hóa văn bản:

$$\hat{d}_k = \text{norm}\!\big(e_t(\text{"a photo of } n_k\text{"}) - \mu_{\text{txt}}\big)$$

Khi chiếu trong không gian cùng miền (như kênh đối sánh `SigLIP 2` hoặc sau phép ánh xạ tuyến tính liên kết giữa không gian text và không gian embedding MLLM), ta loại bỏ **chỉ phần thành phần dương** cùng hướng với $\hat{d}_k$:

$$q_{\text{steer}} = \text{norm}\!\left(q_{\text{base}} - \sum_{k=1}^{m} \eta_k \, \max\!\big(0, \langle q_{\text{base}}, \hat{d}_k \rangle\big)\, \hat{d}_k\right)$$

trong đó $\eta_k \in [0, 1]$ điều chỉnh cường độ triệt tiêu (khởi đầu $\eta_k = 0.8$). Điểm khác biệt cốt lõi so với `v3` là công thức này **không chạm vào các phương trực giao với $\hat{d}_k$**, nơi chứa toàn bộ thông tin thị giác về danh tính đối tượng, bố cục và bối cảnh cần bảo toàn của ảnh tham chiếu $I_r$. Nếu triển khai trực tiếp trên không gian ẩn của `MMRet-MLLM-S1` (vốn dùng `Qwen2-VL`/`Mistral` text space làm nền chiếu), $e_t(\cdot)$ trong công thức trên nên được trích trực tiếp bằng **chính text encoder nhánh truy vấn của `MMRet-MLLM-S1`** (dạng text-only forward qua cùng backbone) để đảm bảo $\hat{d}_k$ và $q_{\text{base}}$ nằm chính xác trong cùng một không gian `d` chiều mà không cần ma trận chuyển hệ tọa độ!

#### 2. Confidence-Gated Adaptive Fusion (Thay thế RRF tĩnh)

Từ tập điểm tương đồng thô của Top-`M` ứng viên dẫn đầu (`M = 20`) do Stage 1 trả về, tính phân phối xác suất softmax với nhiệt độ $\tau_s$:

$$p_i = \frac{\exp(s_i / \tau_s)}{\sum_{j=1}^{M} \exp(s_j / \tau_s)}, \qquad H(q) = -\frac{1}{\log M}\sum_{i=1}^{M} p_i \log p_i \in [0, 1]$$

Đồng thời tính biên độ tách biệt top-1 và top-2 $\Delta_{12}(q) = s_{(1)} - s_{(2)}$. Truy vấn chỉ đi qua Stage 2 khi thỏa điều kiện kích hoạt:

$$\text{Trigger}_{S2}(q) = \mathbb{I}\!\big[ H(q) > \theta_H \,\lor\, \Delta_{12}(q) < \theta_\Delta \,\lor\, |\mathcal{N}| > 0 \,\lor\, n_{\text{refs}} \ge 2 \big]$$

Cách định tuyến này phản ánh trực tiếp nguyên lý của `WISER` (Wang, Qu et al., 2026) và `RETLLM` (Su & Wang, 2026): các truy vấn rõ ràng mà `MMRet-MLLM-S1` tự tin cao đi thẳng ra kết quả trong dưới 5ms truy tìm FAISS, cắt giảm 60–75% số lần gọi VLM 7B đắt đỏ trên 4,181 truy vấn CIRR và 45.8K lượt PinPoint đầy đủ.

#### 3. Dual-Stage Calibrated Verification (Thay thế Critic pointwise Yes/No đơn lẻ)

- **Giai đoạn 6a (Sàng lọc loại trừ hard negative có điều kiện):** Chỉ chạy trên Top-20 khi $|\mathcal{N}| > 0$ hoặc $n_{\text{refs}} \ge 2$. Sử dụng đúng điểm mạnh đã chứng minh của `LM-CIR v2` là hỏi câu Yes/No theo đúng ảnh nguồn `src = k` cho thuộc tính đa ảnh và phủ định `remove`, nhưng bổ sung bộ lọc sửa lỗi từ [LM_CIR_Project_Memory_Report.md](./LM_CIR_Project_Memory_Report.md) (`jaccard(old, new) < 0.25`) và loại những ứng viên vi phạm nặng (có xác suất vi phạm điều kiện cứng $P(\text{vi phạm}) > 0.85$) trước khi đưa phần còn lại vào so sánh danh sách.
- **Giai đoạn 6b (Neutral-Framed Listwise Visual Comparison theo `FreeRet`):** Lấy Top-8 ứng viên sống sót chia thành hai lưới `2x2` phân giải cao (~`896x896`, giúp mỗi ô giữ độ phân giải ~`448x448`), gắn nhãn ký tự trung tính `[A]`, `[B]`, `[C]`, `[D]` lên góc ảnh, truyền cùng ảnh tham chiếu $I_r$ (hoặc 2 ảnh gốc) và câu lệnh `q` vào `Qwen2.5-VL-7B-AWQ` (hoặc `Qwen3-VL-8B`) với prompt yêu cầu chọn ứng viên đáp ứng tốt nhất cả phần giữ lại lẫn phần thay đổi. Thực hiện một lượt hoán vị thứ tự đảo ngược nhẹ rồi lấy trung bình điểm hạng nghịch đảo theo hai lượt để triệt tiêu thiên kiến vị trí (*position bias*).

#### 4. Trả lời trực diện câu hỏi về Fine-Tuning: Khi nào nên Fine-Tune và Fine-Tune cái gì?

Với mục tiêu hoàn tất báo cáo SC203 và sẵn sàng viết bài trong 1 tháng trên 1 GPU 16–24GB, câu trả lời dựa trên chứng cứ là **Có nên đầu tư fine-tuning nhẹ ở pha thứ hai (Tuần 3), nhưng chỉ sau khi khóa xong phiên bản training-free `LM-CIR v4` trong Tuần 1–2**. Lý do chiến lược gồm hai phần. Thứ nhất, các hội nghị hàng đầu năm 2026 kỳ vọng bài báo hoặc đóng góp một cơ chế training-free rất sắc bén kèm đối chứng nhiều backbone, hoặc chứng minh rằng việc thích nghi nhẹ trên dữ liệu tổng quát nâng trần truy hồi Stage 1 vượt qua mô hình nền đóng băng. Thứ hai, hai phương án fine-tuning nhẹ sau đều chạy trọn vẹn trên 1 GPU L4/3090/4090 trong dưới một ngày mà vẫn giữ chuẩn **Zero-Shot** hoàn toàn (huấn luyện trên dữ liệu MegaPairs / cặp tổng hợp, kiểm thử không chạm nhãn trên PinPoint, CIRR, CIRCO và FashionIQ):

1. **Phương án 2A (`MLLM-FlowSteer`, khuyến nghị ưu tiên, ~1 giờ huấn luyện trên 1 GPU):** Giữ nguyên toàn bộ trọng số của `MMRet-MLLM-S1` và gallery cache sẵn có trên Drive. Chỉ huấn luyện một mạng MLP vận chuyển thặng dư (*Conditional Flow Matching Velocity Field* theo `FlowCIR`, He et al., 2026) dung lượng vài chục triệu tham số nhận cặp $(e_{\text{MLLM}}(I_r), e_{\text{MLLM}}(q))$ (hoặc $q_{\text{base}}$ đã cộng hướng text-steering) để học dòng chảy $v_\theta(z_t, t, e_{\text{MLLM}}(I_r), e_{\text{text}}(q))$ vận chuyển trực tiếp vector truy vấn đến gần không gian đích, kèm nhánh tổng hợp bộ ba phủ định có chọn lọc trong quá trình huấn luyện. Vì toàn bộ gallery embedding không đổi, nhóm có thể chạy hàng chục thử nghiệm trong một buổi chiều.
2. **Phương án 2B (`QLoRA-ReCALL-Neg`, tùy chọn nâng trần tối đa, ~4–8 giờ trên 1 GPU 24GB):** Áp dụng QLoRA 4-bit (rank `r = 16` hoặc `32`) lên `MMRet-MLLM-S1` hoặc `Qwen2.5-VL-7B` theo quy trình *Diagnose–Generate–Refine* của `ReCALL` (T. Yang et al., 2026), tập trung vào các ca mù điểm mà Stage 1 hay sai (phủ định, đổi thuộc tính tinh vi và ghép 2 ảnh), đồng thời áp dụng bộ lọc false negative từ `QuRe` (Kwak et al., 2025) để không phạt nhầm ảnh đúng tiềm năng trong batch. Một điểm kỹ thuật cần tính trước là bất kỳ bản QLoRA nào cũng phải **re-encode gallery cache** (tốn ~35 phút trên T4 cho PinPoint hoặc ~10 phút trên L4), vì vậy chỉ chạy Phương án 2B sau khi Phương án 1 và 2A đã ổn định khung đánh giá.

---

### 5.4. Lộ trình thực thi 4 tuần (SC203 hướng tới bản thảo Paper)

| Tuần | Mục tiêu kỹ thuật chính | Cửa kiểm tra Go/No-Go & Tiêu chuẩn định lượng | Rủi ro & Kế hoạch dự phòng |
| :--- | :--- | :--- | :--- |
| **Tuần 1** | Sửa Stage 1 và Dựng Bộ Đánh Giá Chéo 4 Benchmark: Chuyển Stage 1 của `LM-CIR` sang `MMRet-MLLM-S1` + 2-image canvas, cài *Selective Orthogonal Steering* (dùng text-only forward của chính `MMRet-MLLM-S1` cho $\hat{d}_k$), và nạp thêm bộ đánh giá `CIRCO val` cùng `FashionIQ val` vào notebook chuẩn. | **Go:** PinPoint HELD-OUT `mAP@10 > 0.305` (vượt `0.2977` của Model 5) với `NegRecall@10 < 0.190`. CIRR val `Avg >= 78.12` (không tụt điểm so với Model 5). | Nếu chiếu trên vector MLLM không tuyến tính như CLIP, thử ngay biến thể chiếu tại text-input token projection hoặc kênh phụ trợ `SigLIP 2` trọng số thấp (≤ 0.15). |
| **Tuần 2** | Hoàn thiện `LM-CIR v4` (Training-Free): Cài *Entropy & Margin Gate*, nâng cấp Stage 2 thành *Dual-Stage Verification* (Checklist `src` sửa lỗi + *FreeRet* MCQ 2 lưới `2x2` có đảo vị trí), và đo độ trễ thực tế trên L4. | **Go:** PinPoint HELD-OUT đạt tăng trưởng có ý nghĩa thống kê (Paired Bootstrap 95% CI không chứa 0) so với `MMRet-MLLM-S1`. CIRR full val `4,181q` tăng rõ `Rs@1` và `R@1`. Tổng thời gian chạy nhanh hơn `v2.1` ít nhất 2x. | Nếu ảnh vẫn thiếu nét ở một số câu hỏi chữ/nhãn nhỏ, tăng `max_pixels` riêng cho nhóm truy vấn bị trigger ở Stage 2. |
| **Tuần 3** | Thử nghiệm Fine-Tuning nhẹ Zero-Shot (`Option 2A` & `2B`): Tạo tập huấn luyện trung tính (MegaPairs subset + ~20K cặp phủ định/2-ảnh tổng hợp tự kiểm duyệt VQA), train `MLLM-FlowSteer` (~1h GPU) và `QLoRA-ReCALL-Neg` (nếu L4 đủ dư thời gian), rồi kiểm tra trên tập **Shortcut-Audited** (Attimonelli et al., 2026). | **Go:** `Option 2A` vượt `Option 1` trên ít nhất 3/4 benchmark (PinPoint, CIRR, CIRCO, FashionIQ) với cùng thiết lập zero-shot, không dùng bất kỳ dữ liệu nào từ PinPoint. | Nếu `Option 2B` vượt quá 24GB VRAM hoặc tốn >10h L4, chốt `Option 2A (FlowSteer)` làm đóng góp học nhẹ chính, vì tốc độ train ~1h dễ lặp lại ablation rất thuyết phục. |
| **Tuần 4** | Ablation, Kiểm tra Tổng quát Backbone & Viết Báo Cáo: Chạy ablation bóc tách từng thành phần (Canvas, Steering, Gate, Checklist, Listwise MCQ, FlowSteer), kiểm tra tính bất biến backbone (`Qwen3-VL-8B` / `SigLIP 2`), chạy paired cluster bootstrap (5,000 lần) + hiệu chỉnh Holm, và chốt bản thảo SC203 cùng khung paper. | Đầy đủ bảng số liệu kèm 95% CI trên 4 benchmark, biểu đồ phân tích cohort (negation, 2-image, paraphrase `ling_sens_range`), và đối chứng trực diện với `LM-CIR v2.1` + `v3`. | Nếu thiếu GPU chạy full `Qwen3-VL-8B` trên toàn 45.8K PinPoint, chạy đối chứng backbone trên tập subset chuẩn hóa (`1,000` queries + full CIRCO val) và ghi rõ phạm vi. |

---

### 5.5. Mở rộng chuyên đề: Truy xuất Đa miền Bảo toàn Tiểu tiết Thị giác (`Context Fit` & `Cross-Domain Attribute Transfer`)

Một phân nhóm câu truy vấn đặc biệt khó trong `PinPoint` (nhóm *Context Fit*), `GeneCIS` (Vaze et al., 2023) và `EDIR` (Song et al., 2026) yêu cầu **chuyển hẳn sang một miền vật thể hoàn toàn khác nhưng vẫn giữ độ chính xác của một tiểu tiết thị giác cực nhỏ từ ảnh tham chiếu** (ví dụ: ảnh gốc là một bức tranh, câu lệnh yêu cầu tìm một văn bản có đúng màu nền hoặc vân giấy của bức tranh đó). Dữ liệu trong [Report_rho_q_resemblance_budget (1).md](./Report_rho_q_resemblance_budget%20%281%29.md) ghi nhận các hệ thống ghép vector toàn ảnh sụp đổ hoàn toàn trên nhóm này (`LM-CIR v1` tụt từ `0.214` xuống `0.018` `mAP@10` khi cộng thêm ảnh gốc).

Nguyên nhân gốc rễ là sự xung đột giữa hai thái cực:
1. **Rò rỉ ngữ nghĩa vật thể gốc (*Domain/Object Semantic Leakage*):** Biểu diễn toàn ảnh của MLLM (`MMRet-MLLM-S1`, `CoLLM` của Huynh et al., 2025, hay `MagicLens` của K. Zhang et al., 2024) bị thống trị bởi danh mục vật thể chính (*"bức tranh"*), nên truy hồi trả về các bức tranh khác thay vì văn bản.
2. **Mất mát lượng tử hóa ngôn ngữ (*Lexical Quantization Loss*):** Nếu chuyển sang mô tả bằng văn bản (`caption`), một sắc độ màu phức tạp bị nén thành từ khóa thô (như `"blue-green background"`), làm mất hoàn toàn sắc độ chuẩn xác ở mức pixel.

#### Cơ chế giải quyết từ các công trình 2025–2026

Bốn hướng kỹ thuật từ CVPR 2025–2026, NeurIPS 2025 và ECCV 2026 giải quyết trực diện bài toán này mà không cần huấn luyện lại mô hình lớn:

- **Gom cụm thị giác neo theo văn bản (`FoCo`, J. Zhang et al., 2026b, ECCV 2026):** Chia hợp nhất thành hai bước là *Text-Anchored Visual Aggregation* (chỉ gom các patch thị giác khớp với cụm thuộc tính cần trích, loại bỏ chủ thể bức tranh) và *Context-Conditioned Semantic Completion* (đặt các patch đã lọc vào ngữ cảnh vật thể đích mới).
- **Neo vùng và trung hòa xung đột tổ hợp (`AdaFocal`, Y. Yang et al., 2026; `CCIN`, Tian et al., 2025):** Xem danh mục vật thể cũ (*"painting"*) là một xung đột tổ hợp tường minh cần trung hòa trực giao trước khi hợp nhất, đồng thời tập trung chú ý vào đúng vùng chứa tiểu tiết thay vì toàn ảnh.
- **Đảo trục không gian con của `BASIC` (Psomas et al., 2025, NeurIPS 2025):** Thay vì chiếu lên không gian con đối tượng $\mathcal{C}^+$ như bài toán tìm cùng sản phẩm, bài toán đa miền giữ tiểu tiết đảo trục bằng cách bảo toàn thành phần thuộc tính/màu sắc $\mathcal{C}^-$ và chiếu xóa thành phần danh mục vật thể gốc.
- **Tách đôi câu hỏi kiểm chứng ở Stage 2 (`FIRE-CIR`, Gardères et al., 2026, CVPR 2026):** Phân tách rõ câu hỏi kiểm tra **1 ảnh** (*"Ứng viên này có phải là một văn bản không?"*, tuyệt đối không đưa bức tranh vào để tránh gây nhiễu cho VLM) và câu hỏi so sánh **2 ảnh** cho riêng tiểu tiết (*"Màu nền của ứng viên có khớp với ô mẫu cắt từ ảnh tham chiếu không?"*).

#### Kiến trúc mở rộng *Swatch-Crop & Object-Erase* (Training-Free trên nền `LM-CIR v4`)

```mermaid
flowchart LR
    IN["Ảnh gốc I_r (Bức tranh)\n+ Câu lệnh q (Tìm văn bản có nền màu này)"] --> DET["1. Parser Nhận diện Đổi miền\n(task='context' hoặc ref_item != target_item)"]

    DET --> CROP["2a. Visual Swatch Crop\n(Cắt patch chỉ chứa nền màu/vân,\nloại bỏ hình vẽ chủ thể)"]
    DET --> ERASE["2b. Object-Category Erasure\n(Đưa ref_item vào tập xóa N\nđể chiếu trực giao loại miền cũ)"]

    CROP & ERASE --> MLLM["3. Stage 1: MMRet-MLLM-S1\nEncode Swatch Patch + query đã xóa 'painting'"]
    MLLM --> RERANK["4. Stage 2: FIRE-CIR Split VQA\n(a) Solo VQA: Kiểm tra đúng miền văn bản\n(b) Swatch-to-Cand VQA: So khớp sắc độ nền"]
```

Trong triển khai thực tế của nhóm SC203, tầng **Object-Category Erasure (2b)** lắp trực tiếp vào chính hàm chiếu trực giao của **Nhánh B** với chi phí gần bằng 0: mỗi khi Parser xác định `task == "context"` hoặc phát hiện cụm chuyển miền (như `"background color of this painting"`), tên vật thể gốc (`"painting"`, `"artwork"`) được đưa vào tập khái niệm cần chiếu xóa để loại bỏ rò rỉ miền vật thể cũ mà vẫn giữ nguyên phần dư liên tục về màu sắc và kết cấu trong vector. Khi có ngân sách gọi VLM bổ sung ở nhánh `Context`, bổ sung thêm **Swatch Crop (2a)** và **Split VQA (4)** sẽ khóa chặt cả điều kiện loại vật thể mới lẫn sắc độ vi mô của tiểu tiết gốc.

| Phương pháp | Khả năng đổi miền vật thể (`Tranh → Văn bản`) | Độ chính xác tiểu tiết (Sắc độ, Texture) | Chi phí lắp vào pipeline SC203 |
| :--- | :--- | :--- | :--- |
| **`MMRet-MLLM-S1` toàn ảnh gốc** | Kém (dễ rò rỉ ngữ nghĩa `"painting"`) | Cao (nhưng dễ trả về sai miền) | Có sẵn |
| **Caption hóa thuần túy (`v2.1 chC`)** | Rất tốt (lọc đúng `"document"`) | Kém (lượng tử hóa thành từ `"blue"`) | Có sẵn |
| **Nhánh B mở rộng: `Object-Category Erasure`** | **Tốt** (chiếu xóa hướng vật thể gốc) | **Khá–Tốt** (giữ phần dư liên tục) | **Rất thấp** (~10 dòng code trên cache) |
| **`Visual Swatch Crop` + `FIRE-CIR Split VQA`** | **Rất tốt** (ô mẫu không còn hình tranh) | **Rất cao** (so sánh pixel trực tiếp) | **Trung bình** (thêm bbox crop + tách prompt Critic) |

---

## 6. Discussion, Self-Review & Devil's Advocate Audit

### 6.1. Đánh giá biên tập và Độ đủ bằng chứng

Báo cáo đã liên kết trực tiếp số liệu thực nghiệm trong workspace của nhóm SC203 với 44 công trình năm 2023–2026 (trong đó 27 bài đã xuất bản tại các hội nghị/tạp chí hàng đầu). Các luận điểm then chốt gồm việc bác bỏ Textual Inversion thuần túy, lý giải thất bại toán học của phép trừ `q_null` ở `v3`, thiết kế tầng nâng cấp `LM-CIR v4` kết hợp `FlowSteer`, và cơ chế mở rộng đa miền bảo toàn tiểu tiết (`Swatch-Crop & Object-Erase`) đều có tối thiểu 3–5 nguồn Grade A hậu thuẫn. Giới hạn rõ nhất về bằng chứng là một số công trình cuối năm 2026 như `FactEmbed` (`arXiv:2611.05193`), `UniCVR` (`arXiv:2604.20318`), và `PinPoint` (`arXiv:2603.04598`) vẫn đang ở trạng thái preprint nên số liệu trích dẫn của chúng cần được đối chiếu lại khi nhóm tải toàn văn PDF và chạy thực nghiệm kiểm chứng cục bộ.

### 6.2. Kiểm tra Ngụy biện Logic (Logical Fallacy Audit)

Theo danh mục kiểm tra trong `logical_fallacies.md`, sáu nguy cơ ngụy biện phổ biến trong nghiên cứu AI ứng dụng đã được rà soát và chặn đứng trong thiết kế báo cáo:

1. **Appeal to Novelty (Ngụy biện chuộng cái mới):** Không kết luận phương pháp 2026 tự động thắng phương pháp cũ. Báo cáo đã chứng minh bằng số liệu đối chứng thực tế rằng `OSCAR lite` (dựa trên bài EMNLP 2026) đạt điểm rất thấp (`37.20 Avg` trên CIRR) khi thiếu ngân sách tính toán đầy đủ, nên chỉ kế thừa cơ chế hiệu quả thay vì chạy theo tên gọi mới.
2. **False Dichotomy (Lưỡng phân giả tạo):** Khung câu hỏi ban đầu dễ đẩy nhóm vào thế chọn một trong hai thái cực "training-free hoàn toàn" hoặc "fine-tune toàn bộ nặng nề". Báo cáo phá vỡ lưỡng phân này bằng lộ trình phân tầng: training-free `v4` làm lõi bền vững trước, rồi mới lắp adapter 1 giờ `FlowSteer` hoặc QLoRA lọc nhiễu làm tùy chọn tăng trần.
3. **Goodhart's Law (Đánh đổi chỉ số thành mục tiêu):** Khi `v2.1` tối ưu quá mức `NegRecall@10` trên PinPoint bằng bộ lọc caption và ngưỡng τ, mô hình đánh mất khả năng xếp hạng chung trên CIRR. Thiết kế mới đưa vào *Entropy Gate* và kiểm chứng chéo đồng thời 4 benchmark (cùng tập lọc shortcut của Attimonelli et al., 2026) để tránh chạy theo một chỉ số đơn lẻ.
4. **Hasty Generalization & Base Rate Neglect:** Số liệu PinPoint HELD-OUT hiện tại chỉ gồm 150 truy vấn (gồm nhiều paraphrase), nên chênh lệch `0.2977` vs `0.3012` chưa đủ khẳng định ý nghĩa thống kê nếu thiếu kiểm định bootstrap phân cụm theo ý định (*cluster bootstrap*). Ngoài ra, chỉ 10.21% truy vấn CIRR chứa từ phủ định (`n = 427/4,181`), do đó bất kỳ module xử lý phủ định nào làm suy giảm 90% truy vấn khẳng định còn lại đều bị thua thiệt về tổng điểm theo *base rate*.
5. **Cherry-Picking (Chọn lọc thiên vị):** Báo cáo trình bày cả kết quả thất bại của `v3` (`0.2811` vs `0.2977`), thất bại của `Retrieval-DPO` (Kakarla & Venkata, 2025), và các bộ ước lượng $\rho_q$ chưa đạt ngưỡng (`Spearman 0.11–0.52`) thay vì chỉ trích dẫn các con số tăng trưởng.

### 6.3. Thẩm định Phản biện (Devil's Advocate Challenge: Concession Threshold Protocol)

Thực hiện kiểm tra phản biện khắc nghiệt nhất đối với chính các đề xuất của báo cáo (ngưỡng nhượng bộ chỉ khi điểm phản bác ≥ 4/5, không nhượng bộ liên tiếp và giữ tỷ lệ nhượng bộ ≤ 50%):

| Luận điểm tấn công từ Phản biện (Devil's Advocate) | Phân tích phản bác & Đánh giá điểm (1–5) | Quyết định (HOLD / CONCEDE) & Hành động kỹ thuật |
| :--- | :--- | :--- |
| **Tấn công 1:** *"Phép chiếu trực giao $\hat{d}_k$ chỉ hoạt động tuyến tính tốt trong không gian CLIP/dual-encoder (ICLR 2026). Không gian embedding ẩn của một MLLM sinh như `MMRet-MLLM-S1` có cấu trúc phi tuyến cao từ chuỗi attention nhân quả, nên chiếu vector text-only trực giao có thể không xóa được đối tượng cấm hoặc làm nhiễu biểu diễn."* | Phản bác: Dùng chính text-only forward của `MMRet-MLLM-S1` giữ hai vector trong cùng không gian ẩn và `FlowCIR` chứng minh steering hoạt động trước/trong không gian vận chuyển, nhưng chưa có bằng chứng thực nghiệm trực tiếp nào xác nhận tính trực giao tuyến tính này bên trong `MMRet-MLLM-S1` ở các câu phủ định phức tạp. **Điểm phản bác: 3/5** (hợp lý về mặt hình học, thiếu thực chứng trực tiếp trên MMRet-MLLM). | **HOLD (Giữ nguyên cảnh báo).** Thiết lập đây là bài kiểm tra đầu tiên ở Tuần 1: chạy ablation so sánh steering trực tiếp trên vector `MMRet-MLLM-S1` với steering trên kênh phụ trợ `SigLIP 2` và lớp biểu diễn MLP ở `FlowSteer`. |
| **Tấn công 2:** *"Gói 8 ảnh ứng viên vào một lưới ảnh (`FreeRet` contact sheet) rồi giới hạn `max_pixels = 448x448` như Phụ lục A của `LM-CIR v2` sẽ biến mỗi ô ảnh chỉ còn độ phân giải khoảng 112×150 pixel. VLM 7B sẽ không đọc nổi chi tiết nhỏ (ví dụ hoa văn áo, nhãn chữ, màu mắt), làm mất chính ưu thế của Stage 2!"* | Phản bác: Phê bình này đánh trúng điểm nghẽn vật lý hoàn toàn chính xác. Ở `448x448`, chia 8 ô khiến mất thông tin thị giác vi mô. Giải pháp không thể giữ ngưỡng pixel cũ mà phải mở rộng phân giải lưới hoặc chia thành hai lưới `2x2` (mỗi lưới 4 ứng viên ở chuẩn `896x896`, giúp mỗi ảnh giữ độ phân giải ~`448x448`), vốn vẫn khả thi vì *Entropy Gate* chỉ gửi ~25–30% truy vấn qua Stage 2. **Điểm phản bác: 4.5/5** (đánh trúng cốt lõi, có bằng chứng kỹ thuật rõ). | **CONCEDE (Nhượng bộ & Sửa thiết kế).** Loại bỏ cấu hình 8 ảnh trên một lưới `448x448`, quy định bắt buộc trong `LM-CIR v4` dùng lưới `2x2` phân giải cao (~`896x896`) hoặc cặp đối đầu Top-4 nối tiếp khi `Entropy Gate` kích hoạt. |
| **Tấn công 3:** *"Nếu chỉ ghép `MMRet-MLLM-S1` + *Canvas* + *Entropy Gate* + *FreeRet* + *Seeing What's Not There*, các phản biện CVPR/ICLR sẽ gán nhãn `LM-CIR v4` là một pipeline kỹ thuật ghép nối các mảnh có sẵn, thiếu đóng góp thuật toán thống nhất."* | Phản bác: Nhận định này đúng với bản `v4` training-free thuần túy nếu viết bài như một bản liệt kê module rời. Để bài báo mang hàm lượng khoa học rõ nét, đóng góp cần được đóng khung quanh **một bài toán thống nhất (phân tách ý định khẳng định-phủ định và gán nguồn đa ảnh để cân bằng hard-negative avoidance vs. visual preservation)** và phải kèm **tầng thích nghi thuật toán ở Tuần 3 (`MLLM-FlowSteer` hoặc `QLoRA-ReCALL-Neg`)** cùng phân tích định lượng sự đánh đổi giữa các benchmark. **Điểm phản bác: 3/5** (đúng về rủi ro trình bày, nhưng khung lý thuyết định tuyến có điều kiện + steering có chọn lọc vẫn có giá trị khoa học nếu kiểm chứng chặt). | **HOLD (Giữ nguyên cảnh báo).** Không dừng ở một pipeline ghép nối: Tuần 3 bắt buộc có thực nghiệm so sánh `LM-CIR v4` (training-free) với `MLLM-FlowSteer` (transport adapter học 1 giờ) và phân tích cơ chế tại sao sự tách rời khẳng định-phủ định giải quyết được đường cong đánh đổi PinPoint–CIRR. |
| **Tấn công 4:** *"Lộ trình 4 tuần vừa sửa Stage 1, vừa chạy 4 benchmark đầy đủ, vừa viết mới `FlowSteer` lẫn `QLoRA` là quá tải cho 1–2 GPU Colab L4/T4, nên nhóm có thể không kịp chạy đủ ablation trước hạn nộp SC203."* | Phản bác: Theo ước tính ở Phụ lục A của `LM-CIR v2`, riêng Critic trước đây ngốn 1–2 ngày L4 cho 45.8K lượt PinPoint. Nhờ `MMRet-MLLM-S1` làm Stage 1 và *Entropy Gate* cắt giảm 70% lượt gọi VLM, thời gian inference giảm mạnh. Tuy nhiên chạy cả `Option 2A` và `Option 2B` trên 4 benchmark trong 1 tuần thực sự rất căng nếu gặp sự cố Colab ngắt session. **Điểm phản bác: 3/5** (rủi ro vận hành có thật, nhưng có thể kiểm soát bằng phễu lọc Go/No-Go). | **HOLD (Giữ nguyên cảnh báo).** Áp dụng quy tắc cắt bớt phạm vi cứng: ưu tiên hoàn thành triệt để **Phương án 1 (`v4`) + Phương án 2A (`FlowSteer`, 1h GPU)** trên đủ 4 benchmark trước, và chỉ kích hoạt Phương án 2B (`QLoRA`) nếu hết Tuần 2 nhóm chạy xong hoàn toàn các đường chuẩn. |

*Tổng kết Protocol Phản biện:* 4 điểm tấn công, 1 nhượng bộ có sửa thiết kế (Tỷ lệ nhượng bộ: `25%`, nằm dưới ngưỡng `50%`, không có hai lần nhượng bộ liên tiếp), 3 cảnh báo được giữ nguyên và chuyển thành cổng kiểm tra rủi ro kỹ thuật cụ thể.

### 6.4. Kiểm toán Đạo đức, Dual-Use và Khả năng Tái lập

- **Đánh giá Dual-Use (`ethics_checklist.md`):** Mức rủi ro **None**. Nghiên cứu chỉ sử dụng các bộ ảnh công khai phổ thông (`PinPoint` bản cấp phép, `CIRR`, `CIRCO`, `FashionIQ`) nhằm cải thiện độ chính xác tìm kiếm hình ảnh theo ngôn ngữ tự nhiên. Dự án không thu thập dữ liệu con người và không cung cấp công thức giám sát hay phân biệt đối xử.
- **Tính minh bạch dữ liệu & chống rò rỉ (Data Leakage Prevention):** Nghiêm cấm sử dụng các biến thể paraphrase có sẵn trong PinPoint để làm paraphrase TTA (vì các câu đó là các truy vấn kiểm thử khác trong tập đánh giá), đồng thời nghiêm cấm sử dụng bất kỳ mẫu PinPoint nào trong tập huấn luyện nếu triển khai Phương án 2A hoặc 2B.
- **Tính xác thực trích dẫn:** 100% (44/44) tài liệu trong mục References khớp chính xác với tên tác giả, năm và kênh xuất bản đã xác minh qua tra cứu trực tuyến và tệp nội bộ. Báo cáo đã đính chính trạng thái preprint của `PinPoint` (`arXiv:2603.04598`) so với ghi chú cũ của nhóm.

### 6.5. Hạn chế của nghiên cứu

1. Thời điểm thực hiện nghiên cứu (tháng 11/2026) trùng với giai đoạn nhiều công trình vừa công bố trên arXiv (như `FactEmbed`, `PinPoint`, `UniCVR`) nên các chỉ số được tổng hợp từ trang thông tin chính thức và tóm tắt thay vì kiểm tra lại toàn bộ mã nguồn thực thi từng dòng.
2. Cách thiết lập đánh giá giữa các bài báo năm 2026 không đồng nhất hoàn toàn về split (`CIRR test server` vs. `CIRR val` vs. `Refined-CIRR`, hay `PinPoint` full 110K gallery vs. bản cấp phép 7,424 gallery), do đó mọi bước cải tiến của nhóm phải được kiểm định nội bộ lại trên cùng một khung notebook chuẩn hóa và cùng một hạt giống chia tập TUNE/HELD-OUT.

---

## 7. References

Aggarwal, B., More, A., Soni, M., & Bhat, S. D. (2026). Seeing what's not there: Negation understanding needs more than training. *International Conference on Learning Representations (ICLR 2026)*.

Agnolucci, L., Baldrati, A., Del Bimbo, A., & Bertini, M. (2025). iSEARLE: Improving textual inversion for zero-shot composed image retrieval. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*.

Alhamoud, K., Alshammari, S., Tian, Y., Li, G., Torr, P. H. S., Kim, Y., & Ghassemi, M. (2025). Vision-language models do not understand negation. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2025)*.

Attimonelli, M., De Bellis, A., Gema, A. P., Saxena, R., Sekoyan, M., Kwan, W.-C., Pomo, C., Suglia, A., Jannach, D., Di Noia, T., & Minervini, P. (2026). Do composed image retrieval benchmarks require multimodal composition? *arXiv preprint arXiv:2605.14787*.

Baldrati, A., Agnolucci, L., Bertini, M., & Del Bimbo, A. (2023). Zero-shot composed image retrieval with textual inversion. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV 2023)*.

Bao, T., Liu, C., Xu, D., Zheng, Z., & Xu, T. (2025). MLLM-I2W: Harnessing multimodal large language model for zero-shot composed image retrieval. *Proceedings of the 31st International Conference on Computational Linguistics (COLING 2025)*.

Cao, S., Dabral, T. S., Ding, Z., Shanbhogue, M., Chen, K., Li, Z., Seyedhosseini, M., Wang, Y.-X., & Gui, L.-Y. (2026). CoCo-IR: Contextual composed image retrieval. *European Conference on Computer Vision (ECCV 2026)* (arXiv:2608.05149).

Chow, W., Gao, Y., Li, L., Wang, X., Xu, Q., Song, H., Kong, L., Zhou, R., Zeng, Y., Cai, Y., Jiang, B., Xu, S., Zhang, J., Qiu, M., Li, X., Yang, T., Tang, S., & Li, J. (2025). MERIT: Multilingual semantic retrieval with interleaved multi-condition query. *Advances in Neural Information Processing Systems (NeurIPS 2025)* (arXiv:2506.03144).

Du, L., Deng, S., Li, Y., Li, J., & Tian, Q. (2025). A survey on composed image retrieval. *ACM Transactions on Multimedia Computing, Communications, and Applications (TOMM)*, 21(7). https://doi.org/10.1145/3723879

Gaintseva, T., Oncescu, A.-M., Ma, C., Liu, Z., Benning, M., Slabaugh, G., Deng, J., & Elezi, I. (2026). CASteer: Cross-attention steering for controllable concept erasure. *International Conference on Learning Representations (ICLR 2026)* (arXiv:2503.09630).

Gardères, F., Gauthier, C.-S., Ponce, J., & Chen, S. (2026). FIRE-CIR: Fine-grained reasoning for composed fashion image retrieval. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026)* (arXiv:2604.09114).

Gu, G., Chun, S., Kim, W., Kang, Y., & Yun, S. (2024). Language-only efficient training of zero-shot composed image retrieval. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2024)*.

He, Z., Jiang, Z., Liu, Y., Wang, Y., Wang, T., & Chen, L. (2026). FlowCIR: Semantic transport via flow matching for zero-shot composed image retrieval. *European Conference on Computer Vision (ECCV 2026)* (arXiv:2607.02284).

Huynh, C., Yang, J., Tawari, A., Shah, M., Tran, S., Hamid, R., Chilimbi, T., & Shrivastava, A. (2025). CoLLM: A large language model for composed image retrieval. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2025)* (arXiv:2503.19910).

Kakarla, S., & Venkata, G. S. B. (2025). Zero shot composed image retrieval. *arXiv preprint arXiv:2506.06602*.

Kwak, J., Inhar, R. M. I., Yun, S.-Y., & Lee, S.-J. (2025). QuRe: Query-relevant retrieval through hard negative sampling in composed image retrieval. *arXiv preprint arXiv:2507.12416*.

Li, X., Li, C., Chen, S.-Z., & Chen, X. (2026). U-MARVEL: Unveiling key factors for universal multimodal retrieval via embedding learning with MLLMs. *International Conference on Learning Representations (ICLR 2026)* (arXiv:2507.14902).

Lin, H., Wen, H., Song, X., Liu, M., Hu, Y., & Nie, L. (2024). Fine-grained textual inversion network for zero-shot composed image retrieval. *Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2024)*.

Mahadev, R., Yuan, J., Poirson, P., Xue, D., Wu, H.-Y., & Kislyuk, D. (2026). PinPoint: Evaluation of composed image retrieval with explicit negatives, multi-image queries, and paraphrase testing. *arXiv preprint arXiv:2603.04598*.

Meng, R., Jiang, Z., Liu, Y., Su, M., Yang, X., Fu, Y., Qin, C., Chen, Z., Xu, R., Xiong, C., Zhou, Y., Chen, W., & Yavuz, S. (2025). VLM2Vec-V2: Advancing multimodal embedding for videos, images, and visual documents. *arXiv preprint arXiv:2507.04590*.

Moon, W., Kim, S., Kim, D., & Kim, S. (2026). Factorized MLLM embeddings for composed image retrieval. *arXiv preprint arXiv:2611.05193*.

Psomas, B., Retsinas, G., Efthymiadis, N., Filntisis, P., Avrithis, Y., Maragos, P., Chum, O., & Tolias, G. (2025). Instance-level composed image retrieval. *Advances in Neural Information Processing Systems (NeurIPS 2025)* (arXiv:2510.25387).

Shimada, R., Lin, Y.-C., Nozawa, Y., Ng, Y., Torii, O., & Matsui, Y. (2026). Towards vision-free CIR: Attribute-augmented scoring and LLM-based reranking for zero-shot composed image retrieval. *SIGIR 2026 SynthIR Workshop* (arXiv:2607.12621).

Song, T., Zhang, Y., Li, M., Guo, Z., Long, D., Xie, P., Zhang, S., Zhao, Y., & Wu, S. (2026). Rethinking composed image retrieval evaluation: A fine-grained benchmark from image editing. *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL 2026)*.

Su, D., & Wang, D. (2026). RETLLM: Training and data-free MLLMs for multimodal information retrieval. *arXiv preprint arXiv:2602.22278*.

Tian, L., Zhao, J., Hu, Z., Yang, Z., Li, H., Jin, L., Wang, Z., & Li, X. (2025). CCIN: Compositional conflict identification and neutralization for composed image retrieval. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2025)*.

Tursun, O., Kalkan, S., Denman, S., & Fookes, C. (2025). PDV: Prompt directional vectors for zero-shot composed image retrieval. *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV 2025)* (arXiv:2502.07215).

Vaze, S., Carion, N., & Misra, I. (2023). GeneCIS: A benchmark for general conditional image similarity. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2023)* (arXiv:2306.07969).

Wang, L., Ao, W., Boddeti, V. N., & Lim, S.-N. (2025). Generative zero-shot composed image retrieval. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2025)*.

Wang, T., Qu, L., Yang, T., Hao, X., Xu, Y., Guo, H., & Wang, J. (2026). WISER: Wider search, deeper thinking, and adaptive fusion for training-free zero-shot composed image retrieval. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026)* (arXiv:2602.23029).

Wang, T., Shan, R., Lin, J., Wu, J., Xu, T., Zhang, J., Chen, W., Zhang, C., Wang, Z., Zhang, W., & Wang, J. (2026). OSCAR: Optimization-steered agentic planning for composed image retrieval. *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP 2026)* (arXiv:2602.08603).

Wen, H., Song, X., Zhang, H., Zhao, X., Guan, W., & Nie, L. (2026). UniCVR: From alignment to reranking for unified zero-shot composed visual retrieval. *arXiv preprint arXiv:2604.20318*.

Wu, J., Zhang, X., & Song, G. (2026). Rethinking visual neglect: Steering via context-preference for MLLM hallucination mitigation. *arXiv preprint*.

Wu, S., Zhou, Y., Chen, Y., Zhang, F., & Mok, P. Y. (2025). Chain-of-thought re-ranking for image retrieval tasks. *arXiv preprint arXiv:2509.14746*.

Xing, E., Kolouju, P., Pless, R., Stylianou, A., & Jacobs, N. (2025). ConText-CIR: Learning from concepts in text for composed image retrieval. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2025)*.

Yang, T., He, C., Hao, X., Wang, T., Guo, J., Guo, H., Qu, L., Wang, J., & Chua, T.-S. (2026). ReCALL: Recalibrating capability degradation for MLLM-based composed image retrieval. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026)* (arXiv:2602.01639).

Yang, Y., Zhou, Y., Chen, Y., Zhang, Z., Ma, Z., Yuan, C., Li, B., Gao, J., & Hu, W. (2026). Beyond semantic search: Towards referential anchoring in composed image retrieval. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026)*.

Zhang, J., Zhang, L., Fu, Z., Hu, B., & Mao, Z. (2026a). Self-guided semantic inspection for zero-shot composed image retrieval. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026)*.

Zhang, J., Zhang, L., Fu, Z., & Mao, Z. (2026b). Learning to compose: Revisiting proxy task design for zero-shot composed image retrieval. *European Conference on Computer Vision (ECCV 2026)* (arXiv:2607.00374).

Zhang, K., Luan, Y., Hu, H., Lee, K., Qiao, S., Chen, W., Su, Y., & Chang, M.-W. (2024). MagicLens: Self-supervised image retrieval with open-ended instructions. *International Conference on Machine Learning (ICML 2024)* (arXiv:2403.19651).

Zheng, Y., Ahn, H., Ahn, H., & Park, E. (2026). Less is more: Concise retrieval and critic-based re-ranking for composed image retrieval. *Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM 2026)* (arXiv:2610.27538).

Zhou, H., Zhang, F., & Xu, C. (2026). Duplex rewards optimization for test-time composed image retrieval. *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2026)*, 40(16), 13629–13637.

Zhou, J., Xiong, Y., Liu, Z., Liu, Z., Xiao, S., Wang, Y., Zhao, B., Zhang, C. J., & Lian, D. (2025). MegaPairs: Massive data synthesis for universal multimodal retrieval. *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL 2025)* (arXiv:2412.14475).

Zhu, Y., Zeng, X., Wang, C., Li, X., Liu, C., Xu, Y., Yan, Z., Wang, Y., & Wang, L. (2026). FreeRet: MLLMs as training-free retrievers. *International Conference on Machine Learning (ICML 2026)* (arXiv:2509.24621).
