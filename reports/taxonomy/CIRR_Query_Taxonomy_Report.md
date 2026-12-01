# Báo cáo Phân tích Chuyên sâu & Kiểm toán Chất lượng Dữ liệu Bộ Benchmark CIRR (ICCV 2021)

> **Phạm vi báo cáo:** Tập trung **100% vào bản chất nội tại của bộ dữ liệu CIRR** (Liu et al., 2021) thông qua kiểm toán trực tiếp toàn bộ **36.554 truy vấn** và **21.551 ảnh** trên 3 split (`train`, `val`, `test1`) từ nhánh chính thức `cirr_dataset`, kết hợp kiểm tra toàn vẹn **2.297 ảnh `val`** và đo hình học không gian thị giác bằng `OpenCLIP ViT-B-32`. Báo cáo đồng thời đối chiếu cấu trúc nội tại của CIRR với bộ dữ liệu **PinPoint** (Mahadev et al., 2026) dựa trên số liệu đã kiểm toán trong [PinPoint_Query_Taxonomy_Report.md](./PinPoint_Query_Taxonomy_Report.md). *(Báo cáo này không đánh giá, so sánh hay xếp hạng hiệu năng các mô hình truy xuất hay reranker.)*

---

## Tóm tắt Cấu trúc (Structured Abstract)

- **Bối cảnh:** CIRR (*Composed Image Retrieval on Real-life Images*; Liu et al., 2021) là một trong những bộ chuẩn phổ biến nhất cho bài toán truy xuất ảnh kết hợp từ ảnh thật. Tuy nhiên, việc đánh giá các phương pháp trên CIRR thường chỉ dựa vào điểm tổng hợp mà ít có kiểm toán định lượng về cấu trúc phân loại câu lệnh, độ phụ thuộc ảnh gốc và các bất thường vệ sinh dữ liệu.
- **Mục tiêu:** Nghiên cứu này thực hiện kiểm toán toàn diện 6 tệp annotation chính thức (`cap.rc2.*.json`, `split.rc2.*.json`), kiểm tra độ đồng nhất của tập con 6 ảnh (`img_set`), đo hình học thị giác trên tập `val` và kiểm định độ lệch lấy mẫu khi cắt ngưỡng 500 truy vấn đầu.
- **Phương pháp:** Sử dụng quy trình kiểm toán 6 pha trên Python (`analyze_cirr_dataset.py`), phân loại toàn bộ 36.554 câu lệnh vào 7 nhóm biến đổi thị giác (`G1–G7`), trích xuất vector `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`) cho 2.297 ảnh `val`, và kiểm định thống kê Chi-square cùng Z-test hai tỷ lệ.
- **Phát hiện chính:** (1) Số ảnh thực tế trên 3 split là **21.551** (chênh 1 ảnh so với con số `21.552` trong bài báo gốc) và tỷ lệ chia thực tế là **77,21% / 11,44% / 11,35%**. (2) Chỉ **65,54%** câu lệnh chứa dấu hiệu phụ thuộc rõ vào ảnh tham chiếu, trong khi **34,46%** có cấu trúc tự đủ nghĩa (*text-only solvable*). (3) Trong không gian thị giác `ViT-B-32`, độ tương đồng trung bình giữa ảnh tham chiếu và ảnh đích (`0,5763`) chỉ cao hơn trung bình 4 ảnh nhiễu trong `img_set` (`0,5707`) đúng **+0,0056**, khiến **47,36%** truy vấn bị nhiễu trung bình vượt mặt và **78,74%** bị ít nhất 1 ảnh nhiễu vượt mặt. (4) Tập con 500 truy vấn đầu của `val` chỉ phủ **79/503** `img_set` và lệch có ý nghĩa thống kê ở nhóm Đếm `G2` (`-4,43` điểm %, `p = 0,0314`) và Thêm đối tượng `G4` (`+3,66` điểm %, `p = 0,0229`).
- **Hàm ý:** Cần kết hợp kiểm định trên toàn bộ split `val` thay vì tập con đầu, đồng thời chú ý đến tỷ lệ nhiễu đồng thuận (`soft ≥ 0,5` trong distractor) và tỷ lệ câu lệnh giải được chỉ bằng văn bản khi thiết kế benchmark kế cận như PinPoint.

---

## 1. Giới thiệu & Câu hỏi Nghiên cứu (Scoping & FINER RQs)

Bài toán Truy xuất Ảnh Kết hợp (*Composed Image Retrieval*, CIR) yêu cầu hệ thống tìm ảnh đích dựa trên một ảnh tham chiếu (`reference`) và một câu lệnh văn bản mô tả sự thay đổi (`caption`). Ra đời năm 2021 từ nguồn ảnh ghép cặp của NLVR2 (Suhr et al., 2019), CIRR khắc phục hạn chế miền hẹp của các bộ dữ liệu thời trang trước đó bằng ảnh đời thực đa dạng và cơ chế đánh giá trên tập con 6 ảnh (`img_set`).

Để tránh phân tích dàn trải, kiểm toán này được định hình theo 4 câu hỏi nghiên cứu (RQ) đạt chuẩn FINER (*Feasible, Interesting, Novel, Ethical, Relevant*):

- **RQ1 (Đối chiếu công bố):** Số liệu thực đo từ 6 tệp `rc2` chính thức của CIRR có khớp hoàn toàn với các thông số công bố trong bài báo ICCV 2021 (36.554 truy vấn, 21.552 ảnh, tỷ lệ 80/10/10) hay không?
- **RQ2 (Phân loại & Ngôn ngữ):** 36.554 truy vấn của CIRR phân bố ra sao theo bản chất phép biến đổi thị giác (`G1–G7`), và tỷ lệ câu lệnh thực sự phụ thuộc vào ảnh tham chiếu so với câu lệnh tự đủ nghĩa là bao nhiêu?
- **RQ3 (Cấu trúc `img_set` & Hình học Thị giác):** Cơ chế tập con 6 ảnh tạo ra mức độ đồng nhất thị giác nội bộ (`intra-img_set`) lớn tới mức nào so với toàn corpus, và tỷ lệ nghịch đảo khoảng cách thị giác ($\Delta_{\text{vis}} < 0$) xảy ra ở những nhóm nào?
- **RQ4 (Vệ sinh Dữ liệu & Độ lệch Lấy mẫu):** Có tồn tại các bất thường như ảnh hỏng, trùng lặp cặp, rò rỉ nhãn `reference`/`target_hard` vào `target_soft`, hay độ lệch lấy mẫu khi chỉ khảo sát 500 truy vấn đầu của split `val` không?

---

## 2. Phương pháp Kiểm toán & Nguồn Dữ liệu

Toàn bộ kết quả trong báo cáo được tính trực tiếp từ dữ liệu gốc bằng bộ script tái lập trong thư mục dự án (`./`):

1. **Nguồn dữ liệu:** Tải trực tiếp 6 tệp JSON chính thức từ nhánh `cirr_dataset` (commit `2276fba2d2c53862c8ae79ea18e1f1ae03719f56`) của kho lưu trữ `Cuberick-Orion/CIRR`: `cap.rc2.{train,val,test1}.json` và `split.rc2.{train,val,test1}.json`. Toàn bộ **2.297 ảnh** của split `val` được trích xuất và kiểm tra toàn vẹn từng tệp PNG từ `royokong/cirr_imgs`.
2. **Bộ phân loại định tính (`G1–G7`):** Toàn bộ 36.554 câu lệnh được phân loại đơn trị theo thứ tự ưu tiên từ vựng và cú pháp bằng [analyze_cirr_dataset.py](./analyze_cirr_dataset.py), tách biệt 7 nhóm biến đổi thị giác không chồng lấn. Toàn bộ bảng kết quả lưu tại [cirr_queries_classified.csv](./cirr_queries_classified.csv).
3. **Đo hình học không gian thị giác:** Trích xuất vector chuẩn hóa L2 (512 chiều) bằng `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`) cho toàn bộ 2.297 ảnh `val` và tính các đại lượng cosine trên 4.181 truy vấn `val`.
4. **Kiểm định thống kê:** Áp dụng kiểm định Chi-square ($\chi^2$) cho phân phối 7 nhóm `G1–G7` và kiểm định Z hai tỷ lệ (*two-proportion z-test*) khi so sánh 500 truy vấn đầu với toàn bộ 4.181 truy vấn `val`. Mọi số liệu gốc được lưu tại [cirr_dataset_stats.json](./cirr_dataset_stats.json) để đảm bảo không có số liệu hardcode.

---

## 3. Tổng quan Phân tách Split & Đối chiếu với Bài báo Gốc

Khi kiểm toán trực tiếp 6 tệp `rc2`, cấu trúc phân tách của CIRR cho thấy một số sai khác nhỏ nhưng đáng chú ý so với số liệu làm tròn trong bài báo gốc (Liu et al., 2021):

| Chỉ số thống kê | Bài báo CIRR (ICCV 2021) | Thực đo `train` | Thực đo `val` | Thực đo `test1` | Tổng thực đo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Số lượng truy vấn (`triplets`) | 36.554 | **28.225** (77,21%) | **4.181** (11,44%) | **4.148** (11,35%) | **36.554** |
| Số ảnh duy nhất (`split.rc2`) | 21.552 | **16.939** | **2.297** | **2.315** | **21.551** |
| Số ảnh `reference` duy nhất | — | 16.080 | 2.165 | 2.178 | 20.423 |
| Số ảnh `target_hard` duy nhất | — | 16.353 | 2.206 | *Ẩn nhãn* | — |
| Số nhóm `img_set` duy nhất | — | 3.345 | 503 | 503 | 4.351 |
| Kích thước `img_set` = 6 ảnh | 100% | **100,0%** (28.225) | **100,0%** (4.181) | **100,0%** (4.148) | **100,0%** |
| Tỷ lệ có trường `target_soft` | — | **100,0%** (28.225) | **100,0%** (4.181) | *Ẩn nhãn* | — |
| Độ dài câu lệnh (TB / Trung vị / P95) | — | 11,29 / 11,0 / 21,0 | 11,01 / 10,0 / 19,0 | 10,70 / 10,0 / 18,0 | — |

Hai điểm cần lưu ý từ bảng đối chiếu trên:
- **Sai khác số ảnh và tỷ lệ chia:** Tổng số ảnh thực tế trong 3 tệp `split.rc2.*.json` là **21.551 ảnh**, ít hơn 1 ảnh so với con số `21.552` trong bài báo gốc. Tỷ lệ chia truy vấn thực tế là **77,21% / 11,44% / 11,35%**, lệch nhẹ so với mức xấp xỉ 80% / 10% / 10% thường được trích dẫn.
- **Phân bố trọng số `target_soft`:** Trên `train` và `val`, 100% truy vấn đều có từ điển `target_soft` (vì phần lớn chứa chính `target_hard` với điểm `1.0`). Khi bóc tách chi tiết 4 mức trọng số thực tế (`1.0`, `0.5`, `0.2`, `-1.0`), có **1.150 truy vấn `train`** (`530` nhãn `1.0` và `726` nhãn `0.5`) và **96 truy vấn `val`** (`40` nhãn `1.0` và `61` nhãn `0.5`) có thêm ít nhất một đáp án phụ hợp lệ (`≥ 0,5`) ngoài `target_hard` và `reference`. Đồng thời có **2.205 truy vấn `train`** (`3.028` nhãn) và **570 truy vấn `val`** (`807` nhãn) mang trọng số `-1.0` (chỉ định loại trừ rõ ràng).

![Tổng quan phân bố split và trọng số target_soft của CIRR](./cirr_taxonomy_charts/fig01_cirr_splits_and_soft_targets.png)

---

## 4. Hệ thống Phân loại Định tính Phép biến đổi Thị giác (`G1–G7`)

Khác với PinPoint (vốn có 6 nhãn ý định chính thức do MLLM gắn), CIRR chỉ cung cấp cặp ảnh và câu lệnh văn bản tự do. Khi phân rã toàn bộ **36.554 truy vấn** theo bản chất phép biến đổi thị giác giữa `reference` và `target_hard`, dữ liệu phân thành 7 nhóm định tính rõ rệt (`G1–G7`):

| Nhóm định tính | Tổng (`N = 36.554`) | Tỷ lệ | `train` | `val` | `test1` | Độ dài TB | Phụ thuộc Ref | Ví dụ tiêu biểu (Split `val`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **G1: Thuộc tính & Ngoại hình cùng đối tượng** | 7.460 | 20,41% | 19,01% | 23,46% | 26,83% | 10,53 | 54,92% | `#12087`: *"same breed dog, focus on its head"* |
| **G2: Số lượng & Phép đếm** | **10.941** | **29,93%** | **31,09%** | **25,83%** | 26,18% | 12,10 | 68,70% | `#12060`: *"show three bottles of soft drink"* |
| **G3: Phủ định & Loại bỏ chi tiết** | 4.522 | 12,37% | 12,85% | 11,70% | 9,79% | 12,46 | **96,15%** | `#12062`: *"Fewer paper towels per pack"* |
| **G4: Thêm đối tượng & Chi tiết mới** | 4.977 | 13,62% | 14,24% | 12,94% | 10,08% | **12,48** | 76,71% | `#12114`: *"Dog with human instead of another dog"* |
| **G5: Tư thế, Hành động & Góc nhìn** | 3.154 | 8,63% | 8,52% | 9,73% | 8,22% | 10,45 | 52,28% | `#12100`: *"show the animal standing on dirt"* |
| **G6: Bối cảnh, Nền & Bố cục không gian** | 1.920 | 5,25% | 5,03% | 6,12% | 5,86% | 9,40 | **43,91%** | `#12115`: *"put the human in background"* |
| **G7: Chuyển đổi đối tượng / Mô tả mở** | 3.580 | 9,79% | 9,25% | 10,21% | 13,04% | 8,01 | 47,09% | `#12095`: *"shot from an angle so that the surface is visible"* |

Ba phát hiện nổi bật từ bảng phân loại trên:
1. **Dấu ấn NLVR2 làm nhóm Số lượng & Phép đếm (`G2`) chiếm tỷ trọng lớn nhất (29,93%):** Do ảnh gốc của CIRR kế thừa từ bài toán suy luận cặp ảnh NLVR2 (vốn giàu câu hỏi đếm số lượng *two, three, more, fewer*), gần một phần ba toàn bộ truy vấn CIRR xoay quanh biến đổi số lượng thực thể.
2. **Độ dài câu lệnh tỷ lệ thuận với độ phức tạp thao tác:** Nhóm Thêm chi tiết (`G4`: `12,48` từ) và Phủ định/Loại bỏ (`G3`: `12,46` từ) dài hơn rõ rệt so với nhóm Mô tả mở (`G7`: `8,01` từ) và Bối cảnh (`G6`: `9,40` từ).
3. **Dịch chuyển phân bố giữa `train` và `test1`:** Tỷ lệ `G1` tăng từ `19,01%` (`train`) lên `23,46%` (`val`) và `26,83%` (`test1`), trong khi `G2` giảm từ `31,09%` (`train`) xuống `25,83%` (`val`) và `26,18%` (`test1`), phản ánh sự khác biệt nhẹ về mật độ chủ đề giữa các tập ảnh NLVR2 gốc.

![Phân bố 7 nhóm biến đổi định tính G1-G7 trên 3 split của CIRR](./cirr_taxonomy_charts/fig02_qualitative_taxonomy_G1_G7.png)

Hình 10 dưới đây trực quan hóa trực tiếp các mẫu ảnh thật từ split `val` cho từng nhóm `G1–G7`, kèm hai ca biên quan trọng (`#12136` có distractor mang `target_soft ≥ 0,5` và `#14594` có nghịch đảo thị giác $\Delta_{\text{vis}} < 0$):

![Bảng ảnh mẫu thực tế CIRR trên split val cho G1-G7 và 2 ca biên](./cirr_taxonomy_charts/fig10_visual_contact_sheet.png)

---

## 5. Giải phẫu Cấu trúc `img_set` (Tập con 6 Ảnh)

Đặc thù cốt lõi của CIRR là cơ chế đánh giá `Recall_subset@K` trên tập con `img_set` gồm 6 ảnh liên quan. Kiểm toán trên toàn bộ 4.351 `img_set` duy nhất cho thấy:

| Chỉ số cấu trúc `img_set` | `train` | `val` | `test1` |
| :--- | :---: | :---: | :---: |
| Tỷ lệ `len(members) == 6` | 100,0% | 100,0% | 100,0% |
| Tỷ lệ `reference ∈ img_set` | 100,0% (28.225) | 100,0% (4.181) | 100,0% (4.148) |
| Tỷ lệ `target_hard ∈ img_set` | 100,0% (28.225) | 100,0% (4.181) | *Ẩn nhãn* |
| Truy vấn có toàn bộ `target_soft ⊆ img_set` | 96,87% *(884 ca ngoài)* | 93,76% *(261 ca ngoài)* | *Ẩn nhãn* |
| Fan-out truy vấn / `img_set` (TB / Trung vị / Max) | 8,44 / 9,0 / 9 | 8,31 / 9,0 / 9 | 8,25 / 9,0 / 9 |
| Ảnh xuất hiện ở ≥ 2 `img_set` khác nhau | 2.621 (**15,47%**) | 549 (**23,90%**) | 542 (**23,41%**) |
| Truy vấn có distractor mang `target_soft ≥ 0,5` | 937 (**3,32%**) | 63 (**1,51%**) | *Ẩn nhãn* |
| Ngẫu nhiên `Recall_subset@1` vs. Global `Recall@1` | 20,00% vs. 0,0059% | 20,00% vs. 0,0436% | 20,00% vs. 0,0432% |

Những phát hiện này giải thích bản chất hai mặt của `img_set`:
- **Mức độ tái sử dụng cao và không hoàn toàn thuần nhất một chủ đề NLVR2:** Trong `val`, gần một phần tư tổng số ảnh (`23,90%`) tham gia vào từ 2 `img_set` trở lên. Bên cạnh đó, mỗi `img_set` 6 ảnh trên `val` thường kết hợp từ `4` (`148` nhóm), `5` (`147` nhóm) hoặc `6` (`111` nhóm) mã `set_id` NLVR2 khác nhau, chứ không chỉ bó hẹp trong một cặp ảnh NLVR2 duy nhất.
- **Độ khó tương đối giữa Subset và Toàn Corpus:** Khi loại bỏ `reference`, bài toán `Recall_subset@1` chỉ còn 1 ảnh đúng trên 4 nhiễu (mốc ngẫu nhiên **20,00%**), dễ hơn gấp **459 lần** so với tìm 1 ảnh đúng trên 2.296 ứng viên toàn split `val` (mốc ngẫu nhiên **0,0436%**). Tuy nhiên, 4 ảnh nhiễu trong `img_set` có độ tương đồng thị giác rất cao (xem Mục 7), và có **3,32% truy vấn `train`** cùng **1,51% truy vấn `val`** chứa ít nhất một ảnh nhiễu được gắn nhãn `target_soft ≥ 0,5` (như minh họa ở hàng Biên 1 của Hình 10).

![Giải phẫu cấu trúc img_set và phân bố fan-out truy vấn](./cirr_taxonomy_charts/fig03_img_set_anatomy_and_fanout.png)

---

## 6. Cấu trúc Ngôn ngữ, "Text-Only Solvability" & 10 Chiều Thuộc tính

Một câu hỏi thường gặp trong nghiên cứu CIR là liệu câu lệnh văn bản có thực sự cần ảnh tham chiếu hay có thể giải trực tiếp bằng truy xuất văn bản thuần (*text-only retrieval*).

- **Tỷ lệ Phụ thuộc Ảnh gốc vs. Tự đủ nghĩa:** Trên toàn bộ 36.554 truy vấn, có **23.958 câu (65,54%)** chứa các từ chỉ thị, đại từ hồi chiếu hoặc động từ so sánh/chỉnh sửa gắn chặt với `reference` (ví dụ: *same, instead, remove, fewer, another, it, its, darker*), trong khi **12.596 câu (34,46%)** mang cấu trúc mô tả độc lập không chứa dấu hiệu tham chiếu tường minh. Tỷ lệ phụ thuộc ảnh gốc giảm nhẹ qua các split: `66,74%` (`train`), `63,00%` (`val`) và `59,96%` (`test1`).
- **Phân hóa mạnh theo nhóm `G1–G7`:** Nhóm Phủ định `G3` đạt mức phụ thuộc ảnh gốc cao nhất (**96,15%**), tiếp theo là Thêm chi tiết `G4` (**76,71%**) và Đếm `G2` (**68,70%**). Ngược lại, nhóm Bối cảnh `G6` và Mô tả mở `G7` có tỷ lệ câu tự đủ nghĩa lên tới **56,09%** và **52,91%** (ví dụ: *"put the human in background"* hay *"shot from an angle..."*).

![Tỷ lệ phụ thuộc ảnh gốc và phân bố độ dài câu lệnh theo split](./cirr_taxonomy_charts/fig04_text_only_solvability_and_length.png)

Khi quét toàn bộ 36.554 câu lệnh qua **10 chiều thuộc tính thị giác–ngôn ngữ** (Hình 5), ba chiều chiếm ưu thế tuyệt đối là **Vị trí / Không gian (60,76%)**, **Loài vật / Đối tượng (48,30%)** và **Bối cảnh / Nền (40,12%)**, theo sau là **Màu sắc (36,41%)** và **Số lượng / Đếm (34,97%)**. Các chiều tinh tế hơn như **Kích thước / Tỷ lệ (9,97%)**, **Góc chụp / Cận cảnh (9,66%)** và **Ánh sáng / Thời tiết (6,00%)** xuất hiện ít hơn rõ rệt.

![Ma trận 7 nhóm định tính x 10 chiều thuộc tính thị giác-ngôn ngữ](./cirr_taxonomy_charts/fig05_10_visual_attributes_heatmap.png)

---

## 7. Hình học Không gian Thị giác (`OpenCLIP ViT-B-32`, Split `val`)

Để kiểm định khách quan độ khó phân tách thị giác bên trong `img_set`, chúng tôi đo độ tương đồng cosine giữa vector ảnh chuẩn hóa L2 của toàn bộ **4.181 truy vấn `val`** (`2.297` ảnh):

| Nhóm định tính (`val`) | Số câu | $\cos(e_{\text{ref}}, e_{\text{target\_hard}})$ | $\cos(e_{\text{ref}}, e_{\text{dist\_mean}})$ | $\cos(e_{\text{ref}}, e_{\text{dist\_max}})$ | $\Delta_{\text{vis}}$ TB | Nghịch đảo TB ($\Delta_{\text{vis}} < 0$) | Nghịch đảo Max ($\max > \text{Target}$) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1: Thuộc tính & Ngoại hình** | 981 | 0,5720 | 0,5662 | 0,6685 | +0,0058 | 46,99% | 79,00% |
| **G2: Số lượng & Phép đếm** | 1.080 | 0,5881 | 0,5804 | 0,6814 | +0,0077 | 46,57% | 78,89% |
| **G3: Phủ định & Loại bỏ** | 489 | 0,5948 | 0,5846 | 0,6736 | +0,0101 | 46,42% | 77,91% |
| **G4: Thêm đối tượng mới** | 541 | 0,5607 | 0,5580 | 0,6601 | +0,0027 | 47,69% | **81,33%** |
| **G5: Tư thế & Hành động** | 407 | **0,6187** | **0,6007** | **0,6838** | **+0,0180** | **42,75%** | **73,71%** |
| **G6: Bối cảnh & Bố cục** | 256 | 0,5539 | 0,5607 | 0,6576 | **-0,0069** | 50,78% | 79,30% |
| **G7: Đổi đối tượng / Mở** | 427 | 0,5283 | 0,5340 | 0,6399 | **-0,0057** | **53,16%** | 79,86% |
| **Toàn bộ split `val`** | **4.181** | **0,5763** | **0,5707** | **0,6692** | **+0,0056** | **47,36%** | **78,74%** |

Ba bằng chứng hình học quan trọng rút ra từ không gian `ViT-B-32`:
1. **Độ tụ cực cao bên trong `img_set`:** Độ tương đồng cặp trung bình giữa các ảnh trong cùng một `img_set` đạt **0,5546**, cao hơn gấp đôi mức nền ngẫu nhiên toàn corpus `val` (**0,2624**). Điều này xác nhận `img_set` thực sự tạo thành một cụm nhiễu đồng dạng rất chặt về mặt thị giác.
2. **Biên phân tách $\Delta_{\text{vis}}$ gần như bằng 0 và tỷ lệ nghịch đảo lớn:** Trung bình toàn `val`, $\Delta_{\text{vis}} = +0,0056$ quá nhỏ khiến **47,36% truy vấn** (1.980/4.181) có trung bình 4 ảnh nhiễu giống ảnh gốc hơn cả ảnh đích, và **78,74%** (3.292/4.181) có ít nhất 1 ảnh nhiễu vượt mặt ảnh đích. Hai nhóm thay đổi không gian/chủ thể mạnh nhất là `G6` (`-0,0069`) và `G7` (`-0,0057`) có biên âm rõ rệt.
3. **Tính nhất quán của nhãn `target_soft`:** Các ảnh mang `target_soft ≥ 0,5` đạt độ tương đồng với `reference` lên tới **0,7689**, trong khi các ảnh mang `target_soft = -1,0` tụt xuống **0,3514**, phản ánh sự phân tầng nhất quán giữa mức độ tương đồng thị giác và đánh giá của người gắn nhãn.

![Hình học không gian thị giác OpenCLIP ViT-B-32 trên split val](./cirr_taxonomy_charts/fig06_visual_embedding_geometry.png)

---

## 8. Giải phẫu Corpus, Kiểm toán Vệ sinh Dữ liệu & Độ lệch Lấy mẫu

### 8.1. Giải phẫu Corpus & Kiểm toán Vệ sinh Dữ liệu

Khác với nhiều bộ dữ liệu web bị dư thừa ảnh nền hoặc rò rỉ tệp hỏng, kết cấu corpus của CIRR rất gọn nhưng vẫn tồn tại một số điểm cần lưu ý ở cấp độ chú thích:

| Hạng mục kiểm toán | `train` | `val` | `test1` | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| Ảnh không tham gia (`unused_orphan`) | **0** | **0** | **0** | 100% ảnh đều nằm trong ít nhất 1 `img_set` |
| Ảnh chỉ đóng vai trò distractor | 197 (1,16%) | 32 (1,39%) | 137 (5,92%) | Không xuất hiện làm `reference` |
| Ảnh thiếu / hỏng tệp PNG trên đĩa | — | **0 / 0** | — | 2.297/2.297 ảnh `val` đọc sạch |
| Chồng lấn ảnh giữa các split | **0** | **0** | **0** | Tuyệt đối không rò rỉ giữa `train`/`val`/`test1` |
| `reference == target_hard` | **0** | **0** | *Ẩn* | Không có lỗi tự ánh xạ chính mình |
| Cặp có hướng `(ref, target_hard)` trùng lặp | **0** | **0** | *Ẩn* | Mỗi cặp có hướng là duy nhất |
| Cặp đảo chiều (`A→B` và `B→A`) | **106** | **45** | *Ẩn* | Một số cặp được đặt câu lệnh theo 2 chiều |
| `reference ∈ target_soft` | **506** | **37** | *Ẩn* | Ảnh gốc lọt vào từ điển `target_soft` |
| `target_hard ∉ target_soft` | **498** | **37** | *Ẩn* | Không phải 100% `target_hard` có mặt trong `target_soft` |
| Câu lệnh trùng văn bản tuyệt đối | **288** | **24** | **14** | Các truy vấn khác ảnh nhưng trùng y nguyên text |
| Câu lệnh siêu ngắn ($\le 3$ từ) | **285** | **37** | **47** | Trong `test1` ghi nhận câu lệnh rỗng (`0` từ) |

![Giải phẫu corpus và kiểm toán vệ sinh dữ liệu CIRR](./cirr_taxonomy_charts/fig07_corpus_anatomy_and_hygiene_audit.png)

### 8.2. Kiểm định Độ lệch Lấy mẫu của Tập con 500 Truy vấn Đầu (`val[:500]`)

Khi thử nghiệm nhanh trên 500 truy vấn đầu tiên của `cap.rc2.val.json` (so với toàn bộ `4.181` truy vấn `val`), mẫu con này chỉ phủ **79/503** nhóm `img_set` (15,7%) và **321/2.165** ảnh gốc (14,8%). Kiểm định thống kê cho thấy tập 500 đầu **không đại diện đồng nhất** cho toàn split `val` ($\chi^2 = 11,755$, $p = 0,0677$):
- **Lấy mẫu thiếu có ý nghĩa thống kê:** Nhóm Đếm **`G2`** chỉ chiếm **21,40%** ở tập 500 so với **25,83%** trên toàn `val` (**-4,43** điểm %, $z = -2,152$, $p = 0,0314$).
- **Lấy mẫu dư có ý nghĩa thống kê:** Nhóm Thêm chi tiết **`G4`** tăng lên **16,60%** so với **12,94%** (**+3,66** điểm %, $z = +2,276$, $p = 0,0229$).
- **Lệch tỷ lệ phụ thuộc ảnh gốc:** Tập 500 đầu chỉ có **57,80%** câu lệnh phụ thuộc ảnh gốc so với **63,00%** trên toàn `val` ($p = 0,0233$), tức vô tình dễ hơn về mặt *text-only* so với phân bố thật của `val`.

![Kiểm định độ lệch lấy mẫu tập con 500 câu đầu vs Full val](./cirr_taxonomy_charts/fig08_sampling_bias_500_vs_val.png)

---

## 9. Thảo luận Đối chiếu: CIRR (ICCV 2021) vs. PinPoint (CVPR 2026) & Giới hạn

Đặt kết quả kiểm toán CIRR cạnh số liệu thực đo của **PinPoint** (Mahadev et al., 2026) trong [PinPoint_Query_Taxonomy_Report.md](./PinPoint_Query_Taxonomy_Report.md) làm nổi bật bước chuyển dịch thiết kế benchmark CIR trong giai đoạn 2021–2026:

| Phương diện nội tại | CIRR (Liu et al., ICCV 2021) | PinPoint (Mahadev et al., CVPR 2026) |
| :--- | :--- | :--- |
| Quy mô truy vấn / Corpus ảnh | **36.554** truy vấn / **21.551** ảnh (3 splits) | **7.635** truy vấn / **109.600** ảnh (`index_signatures`) |
| Nguồn ảnh & Chủ đề | Ghép cặp NLVR2 (đời thực, thiên về đếm/so sánh) | Ảnh Pinterest 23 miền thị giác (thời trang, nội thất, nghệ thuật) |
| Số ảnh tham chiếu / truy vấn | 100% đơn ảnh | 88,28% đơn ảnh + **11,72%** đa ảnh (`895` câu) |
| Đáp án đúng / Hard Negatives | 1 `target_hard` (+ soft `≥0,5` ở `1,51%–3,32%`) / 4 distractor | Trung bình sạch **8,72** Pos / **32,55** Hard Negatives |
| Cơ chế đánh giá đặc thù | Tập con 6 ảnh (`img_set`) + toàn split `val` (`2.297`) | Toàn corpus `109.600` (không có tập con 6 ảnh) |
| Tỷ lệ Phủ định / Loại bỏ | **12,37%** (`G3` trên toàn bộ CIRR) | **11,09%** (`G2` sau làm sạch nhãn) |
| Tỷ lệ câu lệnh phụ thuộc ảnh gốc | **65,54%** (`34,46%` tự đủ nghĩa) | **89,63%** (`M1+M2+M4` biến đổi/kết hợp; `10,37%` mở `M3`) |
| Bất thường vệ sinh dữ liệu chính | `ref ∈ target_soft` (`506` train / `37` val), câu rỗng `test1` | Lặp `Neg` (99,27%), `None` (88,13%), `Pos ∩ Neg` (4,06%), `Ref1 ∈ Pos` (0,73%) |

![Đối chiếu cấu trúc nội tại giữa CIRR và PinPoint](./cirr_taxonomy_charts/fig09_cirr_vs_pinpoint_comparison.png)

**Giới hạn của kiểm toán hiện tại:** (1) Bộ phân loại `G1–G7` dựa trên quy tắc từ vựng–cú pháp xác định để đảm bảo tính tái lập trên 36.554 câu, chưa thay thế hoàn toàn đánh giá ngữ nghĩa thủ công cho các ca ẩn dụ hoặc viết sai chính tả. (2) Do `test1` ẩn `target_hard` và `target_soft`, toàn bộ phân tích nhãn đích và hình học thị giác tập trung trên `train` và `val` (riêng trích xuất embedding `ViT-B-32` thực hiện trên trọn bộ 2.297 ảnh `val`).

---

## 10. Tài liệu Tham khảo (APA 7.0)

- Baldrati, A., Agnolucci, L., Bertini, M., & Del Bimbo, A. (2023). Zero-shot composed image retrieval with textual inversion. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 15338–15347.
- Liu, Z., Rodriguez-Opazo, C., Teney, D., & Gould, S. (2021). Image retrieval on real-life images with pre-trained vision-and-language models. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2125–2134.
- Mahadev, N., et al. (2026). PinPoint: A benchmark for fine-grained composed image retrieval across visual domains. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*.
- Suhr, A., Zhou, S., Zhang, A., Zhang, I., Bai, H., & Artzi, Y. (2019). A corpus for reasoning about natural language grounded in photographs. *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL)*, 6418–6428.
