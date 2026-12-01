# Báo cáo Phân tích Chuyên sâu Bộ dữ liệu PinPoint: Phân loại Định tính Ảnh, Chuyển giao Miền & Kiểm toán Chất lượng Dữ liệu

> **Phạm vi báo cáo:** Tập trung **100% vào bản chất nội tại của bộ dữ liệu PinPoint** — giải mã trực tiếp toàn bộ **7.635 truy vấn** trong [pinpoint_licensed.parquet](./pinpoint-dataset/pinpoint_licensed.parquet), **109.600 chữ ký ảnh** trong [index_signatures.txt](./pinpoint-dataset/index_signatures.txt), kết hợp **vector hình ảnh** và **ảnh thật** từ tập con **272 truy vấn / 7.424 ảnh** ([PinPoint_MultiModel](./PinPoint_Multimodel_Results/PinPoint_MultiModel/)) để đo hình học thị giác và kiểm định độ lệch lấy mẫu. *(Báo cáo này không đánh giá hay so sánh hiệu năng các mô hình truy xuất.)*

---

## 1. Tổng quan Bộ dữ liệu PinPoint & Chênh lệch giữa Bản mở với Bài báo CVPR 2026

PinPoint (Mahadev et al., CVPR 2026) là benchmark truy xuất ảnh kết hợp (Composed Image Retrieval — CIR) được xây dựng qua quy trình đồng thuận 3 MLLM (GPT-5, Claude 4 Sonnet, Gemini 2.5 Pro) và hậu kiểm 100% bởi con người (loại bỏ ~37% trong tổng số ~12.500 câu đề xuất ban đầu). Tuy nhiên, khi kiểm toán trực tiếp tệp dữ liệu phát hành công khai `pinpoint_licensed.parquet`, chúng tôi ghi nhận một số sai khác định lượng quan trọng so với Bảng 2 và Hình 5 của bài báo gốc:

| Chỉ số thống kê | Bài báo PinPoint (CVPR 2026) | Thực đo `pinpoint_licensed.parquet` (Thô) | Thực đo `pinpoint_licensed.parquet` (Sạch — khử `None` & trùng lặp) |
| :--- | :---: | :---: | :---: |
| Tổng số truy vấn | 7.635 | **7.635** | **7.635** |
| Số ảnh trong corpus (`index_signatures.txt`) | 109.601 *(README: 109.599)* | **109.600** | **109.600** |
| Số ảnh đúng trung bình / truy vấn (`avg_pos`) | 9,1 | 9,07 | **8,72** *(có 1.114 câu lặp Pos)* |
| Số Hard Negative trung bình / truy vấn (`avg_neg`) | 32,8 | 34,59 | **32,55** *(có 6.729 câu chứa `None` & 7.579 câu lặp Neg)* |
| Tỷ lệ truy vấn đa ảnh (`is_single == False`) | 13,4% | **11,72%** (895 câu) | **11,72%** (894 `Composition` + 1 `Complement` `05126`) |
| Tỷ lệ câu hỏi (`is_question == True`) | 16,7% | **16,79%** (1.282 câu) | **16,79%** |
| Tỷ lệ 6 nhãn gốc (`Swap` / `Context Fit` / `Composition` / `Negation` / `Complement` / `Explore`) | 43,4% / 32,6% / 13,4% / 4,2% / 4,0% / 2,4% | **44,51% / 33,01% / 11,71% / 4,30% / 4,02% / 2,46%** | — |

---

## 2. Hệ thống Phân loại Định tính 2 Tầng: 4 Đại nhóm / 8 Nhóm Biến đổi Thị giác–Miền (`G1–G8`)

Sáu nhãn chính thức trong PinPoint (`Swap`, `Context Fit`, `Composition`, `Negation`, `Complement`, `Explore`) mới mô tả **ý định ngôn ngữ bề mặt**, chưa phản ánh đúng **phép biến đổi thị giác giữa ảnh tham chiếu và ảnh đích**. Khi đối chiếu chéo **Miền nguồn (`l1_interest`)** với **Đối tượng đích và thao tác thị giác trong `instruction`**, toàn bộ 7.635 truy vấn phân rã tự nhiên thành **4 Đại nhóm (`M1–M4`) và 8 Nhóm chi tiết (`G1–G8`)**:

![Phân loại chính thức và phân loại định tính G1-G8](./pinpoint_taxonomy_charts/fig01_taxonomy_overview.png)

Biểu đồ luồng dưới đây cho thấy chính xác sự tái phân bổ từ 6 nhãn gốc sang 8 nhóm định tính `G1–G8`:

![Luồng chuyển đổi từ 6 nhãn chính thức sang 8 nhóm định tính](./pinpoint_taxonomy_charts/fig02_alluvial_official_to_qualitative.png)

### Ba phát hiện cốt lõi từ phép ánh xạ `6 nhãn → G1–G8`

1. **`Context Fit` (2.520 câu) thực chất pha trộn 3 bản chất ảnh hoàn toàn khác nhau:**
   - **1.193 câu (47,3%) là `G1` Modify cùng domain theo dịp/phong cách/khí hậu:** Vật thể gốc vẫn giữ nguyên loại hình, chỉ biến đổi phong cách hoặc thích ứng hoàn cảnh (ví dụ: *"Transform this dress into a casual boho-chic style"*, *"Make this car look Nordic"*, *"Rework this chateau to suit prairie weather"*).
   - **978 câu (38,8%) là `G3` Modify khác domain:** Trích xuất bảng màu, họa tiết, chất liệu hoặc phom dáng từ miền X sang một đối tượng thuộc miền Y hoàn toàn khác (ví dụ: bánh kem → khung ảnh, trang phục → nội thất phòng, bầu trời → thiết kế bếp).
   - **298 câu (11,8%) là `G4` Query rộng thực thụ (Context Fit):** Hỏi *"mặc gì ở đây / đặt gì vào bối cảnh này?"* (ví dụ: *"Show me what a person might wear here [mountain]"* `00019`).
2. **`Swap` (3.398 câu) ẩn chứa 497 câu Phủ định/Loại bỏ (`G2`):** Có tới **14,6%** câu mang nhãn `Swap` thực chất yêu cầu xóa bỏ chi tiết (như *"Simplify the pants by removing the cargo pockets"*, *"sleeveless version"*). Ngược lại, trong 328 câu nhãn `Negation` lại có 2 câu (`00964`, `01211`) mang nghĩa thêm mới kèm ràng buộc giữ nguyên (*"Add geometric shapes while keeping the color palette"*), thuộc về `G1` chứ không phải xóa chi tiết.
3. **Kiểm chứng độc lập bằng VLM Parser (`lmcir2_parse_2165f4.json`, N = 222 đơn ảnh):** Kết quả phân rã cấu trúc độc lập xác nhận **`G1` đạt 87,6% `task="edit"`**, **`G2` đạt 100,0% `task="edit"`**, trong khi **`G3` Khác domain đạt 73,7% `task="context"`** và **`G6` Khám phá đạt 100,0% `task="context"`**.

### Bảng Thống kê Chi tiết 8 Nhóm Định tính (`G1–G8`, N = 7.635)

| Đại nhóm | Nhóm chi tiết | Số lượng | Tỷ lệ | Avg Pos (sạch) | Avg Neg (sạch) | Ref1 ∈ Neg | Ví dụ tiêu biểu (Kèm mã & nhãn gốc) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **M1: Modify cùng domain** *(64,75%)* | **G1: Thuộc tính / Bộ phận / Phong cách** | 4.097 | 53,66% | 8,51 | 29,32 | 53,43% | `03544` (`Swap`): *"Make this minimalist styled with brown straps"* |
| **M1: Modify cùng domain** | **G2: Phủ định / Loại bỏ chi tiết** | 847 | 11,09% | **5,89** | 31,78 | **78,39%** | `06179` (`Negation`): *"Remove the tie-dye pattern from the cardigan..."* |
| **M2: Modify khác domain** *(13,15%)* | **G3: Chuyển giao thuộc tính khác miền** | 1.004 | 13,15% | 10,06 | 35,72 | 34,86% | `00108` (`Context Fit`): *"Show me a photoframe that looks like this [cake]"* |
| **M3: Query rộng** *(10,37%)* | **G4: Phù hợp bối cảnh / Địa điểm** | 298 | 3,90% | **11,98** | 29,95 | **24,16%** | `00019` (`Context Fit`): *"Show me what a person might wear here"* |
| **M3: Query rộng** | **G5: Phối đồ / Bổ trợ (`Complement`)** | 324 | 4,24% | 8,60 | 38,15 | 31,48% | `04735` (`Complement`): *"Footwear from the image all-white city styling"* |
| **M3: Query rộng** | **G6: Khám phá mở (`Explore`)** | 170 | 2,23% | 7,19 | 27,85 | 38,82% | `04944` (`Explore`): *"Show me other characters from the show"* |
| **M4: Đa ảnh kết hợp** *(11,72%)* | **G7: Tách & Trộn thuộc tính (`<img1>+<img2>`)** | 578 | 7,57% | 10,08 | **44,52** | **84,95%** | `05797` (`Composition`): *"`<img1>` relaxed pleats, `<img2>` hues"* |
| **M4: Đa ảnh kết hợp** | **G8: Ghép bối cảnh & Hòa trộn phong cách** | 317 | 4,15% | 10,05 | 43,71 | **89,27%** | `05530` (`Composition`): *"`<img1>` pillow, `<img2>` floral embroidery"* |

Hình 12 trực quan hóa trực tiếp các cặp **Ảnh tham chiếu – Positives (đã khử trùng lặp) – Hard Negatives** bằng ảnh thật từ `image_cache.tar`, đồng thời minh họa riêng ca lỗi dữ liệu `Ref1 ∈ Positives` (`01116`):

![Bảng ảnh mẫu thực tế các nhóm định tính và bất thường dữ liệu](./pinpoint_taxonomy_charts/fig12_qualitative_visual_contact_sheet.png)

---

## 3. Bản đồ 23 Miền Thị giác, Ma trận Chuyển miền (`G3`) & 10 Chiều Thuộc tính Ảnh

Phân bố 4 Đại nhóm (`M1–M4`) biến thiên rất mạnh theo từng miền thị giác `l1_interest` (Hình 3):
- **Các miền thiên về `M1 Modify cùng domain`:** `Parenting` (100%), `Children's Fashion` (100%), `Animals` (76%), `Beauty` (67%), `Entertainment` (66%), `Women's Fashion` (60%), `Vehicles` (60%). Đây là các miền có đối tượng trung tâm cố định (quần áo, thú cưng, xe, khuôn mặt).
- **Các miền giàu `M2 Modify khác domain` & `M3 Query rộng`:** `Gardening` (**34%** M2), `Education` (**40%** M2), `Art` (**21%** M2, 23% M3), `Travel` (**39%** M3 + 22% M2), `Design` (28% M3 + 16% M2).
- **Các miền nhiều `M4 Đa ảnh` nhất:** `Gardening` (24%), `Home Decor` (18%), `Men's Fashion` (17%), `Wedding` (16%), `Women's Fashion` (15%).

![Bản đồ 23 miền thị giác theo 4 đại nhóm định tính](./pinpoint_taxonomy_charts/fig03_23_domains_qualitative_mix.png)

Khi bóc tách sâu **1.004 truy vấn `G3 Modify khác domain`** theo ma trận **Miền Nguồn → Đối tượng Đích** (Hình 4), ba dòng chảy chuyển giao chủ đạo lộ diện:
1. **`Art/Design` (343 câu):** Chuyển bảng màu/nét vẽ sang **Trang phục (134)**, **Nội thất/Phòng (94)**, **Trang sức/Mặt dây (40)**, **Vải dệt (33)** và **Bánh/Đồ ăn (25)**.
2. **`Fashion` (227 câu):** Lấy bảng màu và chất liệu trang phục để chuyển sang **Nội thất/Phòng (141)** và **Vải dệt (44)**.
3. **`Nature/Arch/Travel` (109 câu):** Lấy cảm hứng từ bầu trời, núi non, công trình sang **Trang phục (57)** và **Nội thất/Phòng (32)**.

![Ma trận chuyển giao khác miền của nhóm G3](./pinpoint_taxonomy_charts/fig04_cross_domain_transfer_matrix.png)

Ở cấp độ thuộc tính ngôn ngữ–thị giác (Hình 5), **`G3 Khác domain`** tập trung cao nhất vào **Màu sắc / Bảng màu (54,6%)** và **Phong cách / Thẩm mỹ (40,3%)** — những khái niệm trừu tượng dễ tách rời khỏi vật thể gốc; **`G1 Cùng domain`** phân bổ đều giữa **Màu sắc (35,1%)**, **Bộ phận / Cấu trúc (26,6%)** và **Chất liệu (20,8%)**; trong khi **`G7 Đa ảnh thuộc tính`** có mật độ ràng buộc kép dày đặc nhất (**76,5%** Màu sắc, **46,2%** Phong cách, **35,1%** Chất liệu, **32,0%** Phom dáng).

![Ma trận 8 nhóm G1-G8 x 10 chiều thuộc tính thị giác](./pinpoint_taxonomy_charts/fig05_visual_attributes_heatmap.png)

---

## 4. Cấu trúc Ground Truth Sạch, Bẫy Ảnh Tham chiếu & Hình học Không gian Thị giác

### 4.1. Độ lớn tập đáp án & Tỷ lệ `Ref ∈ Hard Negative`

Sau khi làm sạch `None` và phần tử trùng lặp (Hình 6):
- **`G4 Query rộng (Ngữ cảnh)`** có nhiều đáp án đúng nhất (`avg_pos_clean = 11,98`) và ít bị đặt ảnh tham chiếu làm bẫy nhất (`Ref1 ∈ Neg = 24,16%`).
- **`G2 Phủ định`** có ít đáp án đúng nhất (`5,89`) nhưng tỷ lệ bẫy ảnh gốc cực cao (`78,39%`).
- **`G7` & `G8` (Đa ảnh)** có nhiều Hard Negative nhất (`44,52` và `43,71`) và tỷ lệ ảnh tham chiếu nằm trong Hard Negative lên tới **`84,95%–89,27%`** đối với `Ref1` và **`94,46%–97,79%`** đối với `Ref2` (tổng cộng **856/895 = 95,64%** truy vấn đa ảnh đưa `Ref2` vào Hard Negative!).

![Cấu trúc Ground Truth sạch và bẫy ảnh tham chiếu](./pinpoint_taxonomy_charts/fig06_ground_truth_and_ref_trap.png)

### 4.2. Hình học Không gian Thị giác Tham chiếu–Đích (Tập 272 / 7.424 ảnh)

Đo trực tiếp độ tương đồng cosine giữa vector ảnh tham chiếu và tập ảnh đích trong không gian `MMRet-MLLM-S1` (Hình 7) cung cấp **bằng chứng hình học độc lập** cho phân loại `G1–G8`:
- **`G1 Modify cùng domain`:** Nhóm lớn duy nhất có biên khoảng cách dương $\Delta_{\text{vis}} = \cos(e_{\text{ref}}, e_{\text{pos}}) - \cos(e_{\text{ref}}, e_{\text{neg}}) = \mathbf{+0{,}0294}$ ($0{,}4212$ vs. $0{,}3917$).
- **`G2 Phủ định`:** Đảo chiều thành $\Delta_{\text{vis}} = \mathbf{-0{,}0412}$ ($0{,}4087$ vs. $0{,}4499$) kèm độ hội tụ đáp án thấp (`pos_cohesion = 0,3692`), vì Hard Negative vẫn giữ chi tiết cần xóa nên giống ảnh gốc hơn ảnh đúng.
- **`G3 Modify khác domain` vs. `G4 Query rộng (Ngữ cảnh)`:** Cả hai đều có $\cos(e_{\text{ref}}, e_{\text{pos}})$ rất thấp (**$0{,}2823$** ở `G3` và **$0{,}2654$** ở `G4`), nhưng tách biệt rõ ở độ hội tụ nội bộ đáp án: **`G3` có `pos_cohesion = 0,4765`** (các đáp án đúng tụ quanh một vật thể/bảng màu đích cụ thể), còn **`G4` chỉ đạt `0,3321`** (thấp nhất toàn bộ dataset vì câu trả lời mở rộng sang nhiều lựa chọn bối cảnh khác nhau).

![Hình học không gian thị giác tham chiếu-đích theo G1-G8](./pinpoint_taxonomy_charts/fig07_visual_embedding_geometry.png)

---

## 5. Cấu trúc Ngôn ngữ, Nhóm Paraphrase & Nhân khẩu học (Monk Skin Tone)

### 5.1. Cấu trúc Cặp ảnh – Paraphrase

Toàn bộ 7.635 truy vấn được xây dựng từ **`1.158` ảnh gốc duy nhất (`unique img1`)** và **`1.260` cặp ảnh `(img1, img2)` duy nhất** (trung bình `6,06` truy vấn/cặp):
- **44,5% (561/1.260) cặp** có đúng **6 paraphrase** tiêu chuẩn (Hình 8a), 23,4% (295) có 5 paraphrase, nhưng có **69 cặp có $\ge 7$ truy vấn** — cá biệt có các cặp chung ảnh gốc như 1 cặp có tới **754 câu** (do nhiều ý định/tập đáp án khác nhau cùng dùng một ảnh tham chiếu).
- Đáng chú ý, **440/1.260 cặp (`34,9%`)** có từ 2 tập đáp án đúng khác nhau trở lên (vì một ảnh gốc được đặt nhiều câu lệnh khác nhau), và **197/1.260 cặp (`15,6%`)** có sự **mâu thuẫn nhãn chính thức `query_category`** giữa các paraphrase (nhiều nhất là `Context Fit vs Swap`: 89 cặp; `Complement vs Context Fit`: 62 cặp).

![Cấu trúc paraphrase và ngôn ngữ câu lệnh](./pinpoint_taxonomy_charts/fig08_linguistic_and_paraphrase_structure.png)

### 5.2. Phân bố Nhân khẩu học (`skin_tone_bucket`)

Trong 7.635 truy vấn, có **`3.547` truy vấn (`46,46%`)** chứa hình ảnh con người được gắn nhãn thang Monk Skin Tone và **`4.088` (`53,54%`)** mang nhãn `UNKNOWN` (Hình 10):
- Trên 3.547 truy vấn có người: `SECOND_DARKEST` chiếm **33,2%** (1.178), `SECOND_LIGHTEST` **28,8%** (1.022), `LIGHTEST` **22,9%** (813), và `DARKEST` **15,1%** (534).
- Các miền chứa người áp đảo là `Beauty` (86%), `Men's Fashion` (80%), `Women's Fashion` (79%), `Entertainment` (74%). Đáng chú ý, `G2 Phủ định` có tới **88%** truy vấn mang nhãn tông da (do phần lớn câu xóa họa tiết/tay áo nằm ở thời trang nữ).

![Phân bố nhân khẩu học Monk Skin Tone](./pinpoint_taxonomy_charts/fig10_demographics_skin_tone.png)

---

## 6. Giải phẫu Corpus 109.600 Ảnh, Kiểm toán Vệ sinh Dữ liệu & Độ lệch Lấy mẫu Tập 272

### 6.1. Giải phẫu Corpus 109.600 ảnh (`index_signatures.txt`)

- **`77.217` ảnh (70,5%)** là nhiễu nền thuần túy (Pure Distractors — không xuất hiện trong bất kỳ truy vấn, positive hay negative nào).
- **`25.728` ảnh (23,5%)** là Hard Negative duy nhất, **`9.777` ảnh (8,9%)** là Positive duy nhất, và **`1.237` ảnh (1,1%)** là ảnh truy vấn duy nhất (100% ảnh truy vấn đều nằm trong corpus index!).
- Có **`3.438` ảnh (3,1%)** đóng vai trò kép: là Positive của truy vấn này nhưng là Hard Negative của truy vấn khác.

### 6.2. Kiểm toán 7 Bất thường / Lỗi Vệ sinh Dữ liệu (`Dataset Hygiene`, Hình 9b)

1. **Danh sách `negative_candidates` bị trùng lặp ở `7.579/7.635` truy vấn (99,27%)** và **chứa giá trị `None` ở `6.729/7.635` truy vấn (88,13%)** (làm `avg_neg` thô bị đội từ `32,55` lên `34,59`).
2. **Danh sách `positive_candidates` bị trùng lặp ở `1.114/7.635` truy vấn (14,59%)** (đội `avg_pos` thô từ `8,72` lên `9,07`).
3. **Xung đột nhãn trực tiếp (`Pos ∩ Neg != ∅`) ở `310/7.635` truy vấn (4,06%):** Cùng một chữ ký ảnh nằm ở cả danh sách đúng lẫn danh sách sai của cùng một câu truy vấn (`134` Swap, `90` Composition, `70` Context Fit, `7` Complement, `6` Negation, `3` Explore).
4. **Ảnh tham chiếu nằm trong đáp án đúng (`Ref1 ∈ Pos`) ở `56/7.635` truy vấn (0,73%):** Có 56 truy vấn (trong đó **46 câu `Swap`**, 6 `Context Fit`, 3 `Composition`, 1 `Explore`) đặt chính ảnh tham chiếu chưa chỉnh sửa vào `positive_candidates` (minh họa trực tiếp ở hàng cuối Hình 12 với câu `01116`).
5. **Mâu thuẫn nhãn chính thức giữa các paraphrase** ở `197/1.260` cặp `(img1, img2)` (15,6%).
6. **Chênh lệch nhãn `is_single` vs. `Composition`:** Có đúng **1 truy vấn lẻ** (`05126`: *"Show a black sequin hobo like `<img2>` to match `<img1>`"*) có 2 ảnh tham chiếu (`is_single = False`) nhưng lại được gắn nhãn `Complement` thay vì `Composition`.

![Giải phẫu corpus 109.600 ảnh và kiểm toán 7 lỗi vệ sinh dữ liệu](./pinpoint_taxonomy_charts/fig09_corpus_and_hygiene_audit.png)

### 6.3. Kiểm định Độ lệch Lấy mẫu (Sampling Bias) của Tập 272 so với Full 7.635

Khi đối chiếu tập con **272 truy vấn** (`queries_qaed5045a.json`) với toàn bộ **7.635 truy vấn** (Hình 11), tập 272 **không phải mẫu ngẫu nhiên đồng nhất**:
- **Lấy mẫu dư (Over-sampled):** Nhóm **`G3 Khác domain`** chiếm **21,3%** ở tập 272 so với **13,2%** ở toàn bộ PinPoint; nhóm **Đa ảnh (`G7+G8`)** chiếm **18,0%** so với **11,7%**; miền **`Art`** chiếm **18,8%** vs. **10,2%** và **`Home Decor`** chiếm **18,0%** vs. **12,8%**.
- **Lấy mẫu thiếu (Under-sampled):** Nhóm **`G1 Cùng domain`** chỉ chiếm **41,5%** vs. **53,7%**; **`G5 Phối đồ`** **1,8%** vs. **4,2%**; **`Women's Fashion`** **23,5%** vs. **32,8%** và **`Beauty`** **2,6%** vs. **6,6%**.

![Kiểm định độ lệch lấy mẫu tập 272 vs Full 7.635](./pinpoint_taxonomy_charts/fig11_subset272_sampling_bias.png)

---

## 7. Nhật ký Kiểm toán (Errata): Các Sai sót ở Bản Báo cáo Trước đã Khắc phục

1. **Loại bỏ hoàn toàn đánh giá mô hình & reranker:** Gỡ bỏ toàn bộ 6 biểu đồ và các mục phân tích hiệu năng mô hình/reranker để báo cáo tập trung 100% vào bản chất dataset PinPoint.
2. **Sửa lỗi hardcode số liệu ở chú thích biểu đồ:** Các bản cũ ghi cứng số trong footer (`Women's Fashion 2.208` thay vì `2.503`, `Home Decor 1.190` thay vì `978`, tỷ lệ % cũ); toàn bộ 12 biểu đồ mới đều nội suy 100% số liệu trực tiếp từ `pinpoint_dataset_stats.json`.
3. **Nâng cấp bộ phân loại `G1–G8` dựa trên đối chiếu Miền Nguồn × Đối tượng Đích:** Khắc phục lỗi gộp các câu chỉnh phong cách cùng vật thể (*váy → boho*, *xe → Nordic*, *lâu đài → prairie*) vào nhóm khác miền, và loại bỏ 2 câu thêm họa tiết (`00964`, `01211`) bị gắn nhầm nhãn `Negation` ra khỏi nhóm Phủ định `G2`.
4. **Khử trùng lặp ảnh mẫu & minh họa lỗi `Ref1 ∈ Pos`:** Hình 12 mới dùng `dict.fromkeys()` loại bỏ ảnh lặp ở câu `06179`, thay `01116` (vốn dính lỗi `Ref1 ∈ Pos`) bằng ca `G1` sạch (`03544`), và tách riêng `01116` thành hàng minh họa lỗi vệ sinh dữ liệu.
5. **Báo cáo đầy đủ số liệu thô vs. sạch & bổ sung các chiều bị bỏ sót:** Tách rõ `avg_pos`/`avg_neg` thô (`9,07` / `34,59`) với số sạch (`8,72` / `32,55`), bổ sung giải phẫu Corpus `109.600` ảnh, ma trận chuyển miền `G3`, nhân khẩu học `Monk Skin Tone`, `Ref2 ∈ Neg` (`95,64%`), `310` ca xung đột `Pos ∩ Neg`, và độ lệch lấy mẫu của Tập 272.
