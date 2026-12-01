# Báo cáo Phân tích Chuyên sâu & Kiểm toán Chất lượng Dữ liệu Benchmark CIRCO

> **Phạm vi báo cáo:** Tập trung **100% vào bản chất nội tại của benchmark CIRCO** (Baldrati et al., ICCV 2023) — kiểm toán trực tiếp toàn bộ **1.020 truy vấn** gồm **220 truy vấn `val`** ([val.json](./circo-dataset/annotations/val.json)) và **800 truy vấn `test`** ([test.json](./circo-dataset/annotations/test.json)), đối chiếu với **123.403 ảnh** trong metadata COCO `unlabeled2017` ([image_info_unlabeled2017.json](./circo-dataset/COCO2017_unlabeled/annotations/image_info_unlabeled2017.json)), cùng **1.621 ảnh thật** đã tải và trích xuất vector **CLIP ViT-B/32** ([circo_clip_vitb32_val_embeddings.npz](./circo-dataset/circo_clip_vitb32_val_embeddings.npz)). Toàn bộ số liệu được tính trực tiếp từ script và lưu tại [circo_dataset_stats.json](./circo_dataset_stats.json), [circo_queries_classified.csv](./circo_queries_classified.csv) và [circo_hygiene_anomalies.json](./circo_hygiene_anomalies.json). *(Báo cáo này không đánh giá hay xếp hạng hiệu năng các mô hình truy xuất.)*

---

## Tóm tắt Điều hành (Abstract)

- **Bối cảnh & Mục tiêu:** CIRCO (*Composed Image Retrieval on Common Objects in context*) là benchmark truy xuất ảnh kết hợp miền mở đầu tiên cung cấp nhiều đáp án đúng (`gt_img_ids`) trên nền 123.403 ảnh COCO `unlabeled2017`. Nghiên cứu này kiểm toán toàn diện cấu trúc dữ liệu, hệ phân loại phép biến đổi thị giác, hình học không gian ảnh và vệ sinh dữ liệu của CIRCO.
- **Phương pháp:** Áp dụng quy trình kiểm định định lượng hoàn toàn tái lập trên `val` (có ground truth công khai) và `test` (ground truth ẩn), kết hợp bộ phân loại 6 nhóm phép biến đổi `G1–G6` đối xứng chỉ dựa trên cặp `(shared_concept, relative_caption)`, ánh xạ 12 siêu danh mục COCO, đo độ tương đồng cosine trong không gian CLIP ViT-B/32 trên 1.121 ảnh `val` và 500 ảnh nhiễu nền ngẫu nhiên, cùng 10 kiểm tra vệ sinh dữ liệu.
- **Phát hiện chính:** (1) Số lượng GT trung bình trên `val` là **4,16** (trung vị **3**, cực đại **14**, mode **3**), thấp hơn mức trung bình toàn tập **4,53** trong bài báo — cho thấy tập `test` ẩn đạt trung bình **4,635** GT/truy vấn; (2) Phân bố `G1–G6` không có sai lệch lấy mẫu có ý nghĩa thống kê giữa `val` và `test` ($\chi^2 = 7{,}55$, $p = 0{,}1827$); (3) Các ảnh GT mở rộng ở Pha 2 (`ext_gt`) xa ảnh tham chiếu hơn có ý nghĩa thống kê so với `target_img_id` Pha 1 ($\cos = 0{,}7069$ vs. $0{,}7305$, Wilcoxon $p = 1{,}40 \times 10^{-7}$); (4) CIRCO đạt **0 lỗi cấu trúc GT** (`ref ∈ GT = 0`, `target ∉ GT = 0`, lặp GT = `0`, vượt ngưỡng lọc `0,92` = `0`), nhưng tồn tại **1 cặp `(ref, caption)` trùng hệt nhau** trong `test` (`id=251` & `id=631`), **1 ảnh tham chiếu trùng chéo giữa `val` và `test`** (`185057`: `val id=51` & `test id=558`), và **19,51%** truy vấn rò rỉ từ nội dung của `shared_concept` vào `relative_caption`.

---

## 1. Tổng quan Bộ dữ liệu CIRCO & Đối chiếu với Bài báo ICCV 2023

CIRCO được Baldrati et al. (2023) xây dựng qua quy trình 2 pha trên tập ảnh `unlabeled2017` của MS COCO (Lin et al., 2014): Pha 1 ghép cặp `(reference_img_id, target_img_id)` kèm `shared_concept` và `relative_caption`; Pha 2 dùng SEARLE-XL (top-100) kết hợp top-50 ảnh gần `target_img_id` nhất để mở rộng sang nhiều đáp án đúng (`gt_img_ids`). Bảng dưới đây đối chiếu trực tiếp số liệu công bố trong bài báo gốc với kết quả thực đo tách riêng theo từng split:

| Chỉ số thống kê | Bài báo CIRCO (ICCV 2023) | Thực đo `val` (Công khai GT) | Thực đo `test` (Ẩn GT) | Tổng / Hợp nhất (`val + test`) |
| :--- | :---: | :---: | :---: | :---: |
| Tổng số truy vấn | 1.020 *(220 val / 800 test)* | **220** | **800** | **1.020** |
| Tổng số ảnh corpus (`unlabeled2017`) | 123.403 *(bài báo ghi ~120K)* | — | — | **123.403** |
| Tổng số lượt GT (`gt_img_ids`) | 4.624 | **916** *(909 ảnh duy nhất)* | *3.708 (suy ra)* | *4.624* |
| Số GT trung bình / truy vấn (`avg_gt`) | 4,53 | **4,16** *(std = 2,83)* | *4,635 (suy ra)* | *4,53* |
| Phân vị GT (Min / Q1 / Median / Q3 / P90 / Max) | Min 1 / Max 21 / Mode 2 | **1 / 2 / 3 / 6 / 8 / 14** *(Mode = 3)* | — | — |
| Số `reference_img_id` duy nhất | — | **220** *(100%)* | **798** *(99,75%)* | **1.017** *(trùng 1 ảnh `val ∩ test`)* |
| Số `shared_concept` duy nhất | — | **214** | **728** | **913** *(trùng 29 khái niệm `val ∩ test`)* |
| Độ dài trung bình `relative_caption` (từ) | 10,4 | **10,30** *(median = 10)* | **10,56** *(median = 10)* | **10,50** *(±3,62; min 3, max 27)* |

![Tổng quan Benchmark CIRCO: Phân bố Đa đáp án & Đối chiếu val vs. test](./circo_taxonomy_charts/fig01_overview_and_gt_distribution.png)

> [!NOTE]
> **Chênh lệch phân bố GT giữa `val` và `test`:** Trên `val`, không có truy vấn nào vượt quá **14** GT và giá trị mode là **3** (46 truy vấn, nhỉnh hơn mức 2 GT với 45 truy vấn). Trong khi đó, bài báo ghi nhận toàn bộ 1.020 truy vấn có `max = 21` và `mode = 2`, hàm ý những truy vấn có mật độ đáp án dày đặc (15–21 GT) nằm hoàn toàn trong tập `test` ẩn.

---

## 2. Hệ thống Phân loại Định tính (`G1–G6`) & Vai trò của `shared_concept`

### 2.1. Thiết kế bộ phân loại đối xứng & Phân bố `G1–G6`

Do `val.json` có trường `semantic_aspects` (9 nhãn khía cạnh ngữ nghĩa do con người gắn) còn `test.json` không có, việc sử dụng `semantic_aspects` để phân loại sẽ gây lệch thông tin giữa hai split. Vì vậy, chúng tôi xây dựng bộ phân loại quy tắc tường minh hoạt động **đối xứng 100%** trên văn bản `relative_caption` và `shared_concept` cho cả 1.020 truy vấn, ghi nhận đồng thời cả **nhãn đa chiều (multi-label)** lẫn **nhóm chính loại trừ lẫn nhau (`G1–G6`)** theo thứ tự ưu tiên độ đặc hiệu biến đổi: `G6 > G5 > G4 > G3 > G2 > G1`.

![Hệ thống Phân loại Phép biến đổi Thị giác G1-G6 trên Benchmark CIRCO](./circo_taxonomy_charts/fig02_taxonomy_g1_g6_distribution.png)

| Nhóm biến đổi | Bản chất phép biến đổi thị giác | `val` (N=220) | `test` (N=800) | Tổng (N=1.020) | Độ phủ đa nhãn | `avg_gt` (`val`) | Ví dụ tiêu biểu trên `val` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **G1: Attribute / Color / State** | Giữ chủ thể chính, đổi màu sắc, chất liệu, kích thước, trạng thái | 19 (8,64%) | 83 (10,38%) | 102 (10,00%) | 38,4% (392) | **4,74** | `id=2`: *"are being used by a person"* (`hairdressing comb and scissors`) |
| **G2: Action / Pose / View / Count** | Giữ chủ thể, đổi hành động, tư thế, góc máy hoặc số lượng | 38 (17,27%) | 90 (11,25%) | 128 (12,55%) | 45,5% (464) | 4,13 | `id=7`: *"is carrying fruit"* (`a rider on a motorbike...`) |
| **G3: Background / Context / Spatial** | Giữ chủ thể, đổi bối cảnh, địa điểm, thời tiết hoặc bố cục không gian | 36 (16,36%) | 152 (19,00%) | 188 (18,43%) | **45,6% (465)** | **3,67** | `id=14`: *"is on a track and has the front wheel in the air"* |
| **G4: Addition** | Thêm đối tượng, con người hoặc chi tiết đi kèm mới | **68 (30,91%)** | **230 (28,75%)** | **298 (29,22%)** | 41,7% (425) | 4,15 | `id=0`: *"shows two people and has a more colorful background"* |
| **G5: Negation / Removal** | Phủ định, loại bỏ đối tượng hoặc cô lập còn một chủ thể | 28 (12,73%) | 126 (15,75%) | 154 (15,10%) | 16,4% (167) | 4,39 | `id=5`: *"has only one person wearing the same outfit, the photo is zoomed in"* |
| **G6: Subject / Entity / Type Swap** | Thay thế chủ thể/giống loài/loại hình nhưng giữ khái niệm chung | 31 (14,09%) | 119 (14,88%) | 150 (14,71%) | 14,7% (150) | 4,26 | `id=1`: *"has a dog of a different breed and shows a jolly roger"* |

- **Kiểm định cân bằng `val` vs. `test`:** Kiểm định Chi-bình phương trên phân bố 6 nhóm `G1–G6` giữa `val` và `test` cho thấy $\chi^2 = 7{,}55$, $p = 0{,}1827$ ($> 0{,}05$), xác nhận không có độ lệch phân tầng phép biến đổi đáng kể giữa hai split.
- **Tính đa chiều của câu lệnh CIRCO:** Khi xét ở mức đa nhãn, `G3 Background/Spatial` (`45,6%`), `G2 Action/Pose/View` (`45,5%`), `G4 Addition` (`41,7%`) và `G1 Attribute/Color` (`38,4%`) thường xuyên đồng xuất hiện trong cùng một câu truy vấn (ví dụ một câu vừa đổi góc chụp, vừa thêm người, vừa đổi bối cảnh).

### 2.2. Vai trò của `shared_concept` & Bản đồ 12 Siêu danh mục COCO

Ánh xạ **913 `shared_concept` duy nhất** về 12 siêu danh mục chuẩn của COCO (`person`, `animal`, `indoor`, `vehicle`, `food`, `electronic`, `outdoor`, `accessory`, `furniture`, `appliance`, `kitchen`, `sports` và `other`) cho thấy:
- Mặc dù tác giả CIRCO thiết kế bước phân tầng lấy mẫu ảnh tham chiếu theo 12 siêu danh mục để tránh thiên lệch các lớp phổ biến trong COCO (như `stop sign`, `fire hydrant`), trên thực tế nội dung `shared_concept` vẫn tập trung cao vào **`person` (`304/1.020 = 29,80%`)**, tiếp theo là **`animal` (`116 = 11,37%`)**, **`other/scene` (`114 = 11,18%`)** và **`indoor` (`105 = 10,29%`)**, trong khi **`sports` (`18 = 1,76%`)** và **`kitchen` (`22 = 2,16%`)** chiếm tỷ trọng thấp nhất.
- Các `shared_concept` lặp lại nhiều nhất gồm: *"a teddy bear"* (7), *"a white toilet"* (6), *"a living room with a sofa"* (5), *"a kitchen"* (5), *"a bear"* (5), *"a yellow school bus"* (4), *"a fire hydrant"* (4).
- **Tương quan Siêu danh mục × `G1–G6` (Hình 3B):** Nhóm `person` và `animal` có tỷ trọng **`G4 Addition`** và **`G2 Action/Pose`** cao; nhóm `indoor`, `furniture` và `kitchen` tập trung mạnh vào **`G3 Background/Spatial`** và **`G5 Negation`**; còn `food` và `vehicle` có tỷ trọng **`G6 Subject/Type Swap`** nổi bật (ví dụ đổi loại trái cây, đổi loại phương tiện).

![Bản đồ Siêu danh mục COCO và Tương quan với G1-G6](./circo_taxonomy_charts/fig03_supercategory_and_shared_concept.png)

---

## 3. Giải phẫu Cấu trúc Đa Đáp án (`gt_img_ids`) trên tập `val`

Trong 220 truy vấn `val`:
- **29 truy vấn (`13,18%`)** chỉ có đúng **1 GT** duy nhất (tức chỉ có `target_img_id`, không mở rộng thêm được ở Pha 2); **191 truy vấn (`86,82%`)** có từ **2 đến 14 GT**.
- **Chênh lệch `avg_gt` theo nhóm biến đổi (Hình 4A):** Nhóm **`G1 Attribute/Color`** đạt số GT trung bình cao nhất (**4,74** GT/truy vấn) kèm độ đồng nhất nội bộ tập đáp án cao nhất (**`gt_cohesion = 0,8060`**), vì các biến thể màu sắc/trạng thái của cùng một vật thể phổ biến dễ tìm trong 123k ảnh COCO. Ngược lại, **`G3 Background/Spatial`** có ít GT nhất (**3,67** GT/truy vấn) do ràng buộc kép vừa giữ chủ thể vừa khớp bối cảnh không gian cụ thể làm thu hẹp tập ứng viên thỏa mãn.
- **Độ đồng nhất nội bộ (`gt_cohesion`):** Trên 191 truy vấn có $\ge 2$ GT, độ tương đồng cosine trung bình giữa các cặp ảnh trong cùng `gt_img_ids` đạt **0,7618** (trung vị **0,7637**). Tương quan giữa số lượng GT và `gt_cohesion` rất yếu và không có ý nghĩa thống kê (Spearman $\rho = -0{,}1015$, $p = 0{,}1623$), chứng tỏ các truy vấn nhiều GT vẫn giữ được độ hội tụ thị giác ổn định mà không bị loãng thành các ảnh ngẫu nhiên.

![Giải phẫu Cấu trúc Đa Đáp án trên tập val](./circo_taxonomy_charts/fig04_multigt_anatomy_and_target_vs_ext.png)

- **So sánh `target_img_id` (Pha 1) với các ảnh mở rộng `ext_gt` (Pha 2) (Hình 4B):**
  - $\cos(e_{\text{ref}}, e_{\text{target}}) = \mathbf{0{,}7305}$ so với $\cos(e_{\text{ref}}, e_{\text{ext\_gt}}) = \mathbf{0{,}7069}$ (kiểm định Wilcoxon signed-rank: $W = 5.140{,}0$, **$p = 1{,}40 \times 10^{-7}$**).
  - Trong khi đó, $\cos(e_{\text{target}}, e_{\text{ext\_gt}}) = \mathbf{0{,}7644}$.
  - **Ý nghĩa dữ liệu:** Quy trình mở rộng Pha 2 (kết hợp SEARLE-XL top-100 và top-50 lân cận `target_img_id`) đã thu thập được các ảnh đáp án đúng **đa dạng hơn về mặt thị giác so với ảnh gốc** (xa `reference_img_id` hơn `target_img_id`), nhưng vẫn **bám chặt quanh cụm ngữ nghĩa–thị giác của `target_img_id`**.

---

## 4. Cấu trúc Ngôn ngữ của `relative_caption` & Mức độ Phụ thuộc `shared_concept`

Phân tích cú pháp và từ vựng trên toàn bộ 1.020 truy vấn (`val` + `test`) cho thấy đặc trưng ngôn ngữ rất đồng nhất:

- **Độ dài câu lệnh:** Trung bình **10,50 ± 3,62 từ** (`val`: **10,30**, `test`: **10,56**; Mann-Whitney U $p = 0{,}4705$), khớp sát với con số **10,4 từ** trong bài báo gốc. Ngắn nhất là **3 từ** và dài nhất là **27 từ**.
- **Cấu trúc mệnh đề vị ngữ (`Verb-phrase predicate`):** Có tới **99,12%** (`1.011/1.020`) câu `relative_caption` bắt đầu trực tiếp bằng động từ/trợ động từ (`is`, `has`, `shows`, `are`, `have`, `wears`...) để nối tiếp tiền tố giao diện *"Unlike the provided image, I want a photo of `{shared_concept}` that..."*.
- **Đối chiếu các khía cạnh ngữ nghĩa với Bảng 6 bài báo gốc:**
  - **Câu ghép liên từ (`Statement with Conjunction`):** Tỷ lệ thực đo bằng regex trên 1.020 câu đạt **75,39%** (trên `val` theo nhãn gốc là **74,55%**), gần như trùng khớp với **75,1%** trong Bảng 6 bài báo.
  - **Quan hệ không gian & Bối cảnh (`Spatial Relations & Background`):** **45,59%** trên toàn bộ 1.020 câu (`val` nhãn gốc: **45,45%**, bài báo: **45,7%**).
  - **Góc nhìn (`Viewpoint`):** **23,53%** trên toàn bộ 1.020 câu (`val` nhãn gốc: **24,55%**, bài báo: **22,6%**).
  - **Số lượng (`Cardinality`):** **15,10%** theo từ khóa số đếm (`val` nhãn gốc: **16,82%**, bài báo: **22,1%**).
  - **Phủ định (`Negation`):** **16,37%** theo từ khóa phủ định rộng (`val` nhãn gốc: **9,55%**, bài báo: **12,2%**).

![Cấu trúc Ngôn ngữ của relative_caption và Mức độ Phụ thuộc shared_concept](./circo_taxonomy_charts/fig05_linguistic_and_concept_leakage.png)

- **Kiểm định rò rỉ `shared_concept` vào `relative_caption`:** Theo quy tắc gán nhãn trong Phụ lục B.1 của bài báo, người gán nhãn được yêu cầu **không nhắc lại chủ thể đã nêu trong `shared_concept`** vào `relative_caption` để buộc hệ thống phải suy luận chủ thể từ ảnh tham chiếu. Tuy nhiên, khi lọc stopword và đối chiếu từ nội dung giữa `shared_concept` và `relative_caption`, chúng tôi ghi nhận:
  - **`val`:** **36/220 truy vấn (`16,36%`)** lặp lại ít nhất 1 từ nội dung của `shared_concept` trong `relative_caption` (ví dụ `id=1`: `SC="a dog with a hat"`, `RC="has a dog of a different breed..."`; `id=46`: lặp `"kitchen"`, `"island"`).
  - **`test`:** **163/800 truy vấn (`20,38%`)** có hiện tượng lặp từ nội dung tương tự (tổng **199/1.020 = 19,51%**).
  - Như vậy, dù **~80,5%** truy vấn tuân thủ triệt để tính ẩn chủ thể (phụ thuộc hoàn toàn vào `reference_img_id` hoặc `shared_concept`), vẫn có gần **1/5** tập dữ liệu để lọt danh từ chủ thể vào câu lệnh tương đối.

---

## 5. Hình học Không gian Thị giác (CLIP ViT-B/32) trên tập `val`

Sử dụng vector đặc trưng 512 chiều chuẩn hóa $L_2$ trích xuất từ `Qdrant/clip-ViT-B-32-vision` (kiểm định độ tự tương đồng = `1,0000`, độ tương đồng trung bình giữa các cặp ảnh nhiễu nền ngẫu nhiên = `0,4840`), chúng tôi đo hình học tham chiếu–đích–nhiễu nền trên toàn bộ 220 truy vấn `val` (1.121 ảnh `val` + 500 ảnh nhiễu nền ngẫu nhiên `seed=42`):

- **Khoảng cách Tham chiếu–Đích vs. Nhiễu nền (Hình 6A):**
  - $\cos(e_{\text{ref}}, e_{\text{target}})$ đạt trung bình **0,7300** (trung vị **0,7356**).
  - $\cos(e_{\text{ref}}, e_{\text{gt\_mean}})$ đạt **0,7148**, và giá trị gần nhất trong tập GT $\cos(e_{\text{ref}}, e_{\text{gt\_max}})$ đạt trung bình **0,7582**.
  - Trong khi đó, chỉ xét riêng **500 ảnh nhiễu nền ngẫu nhiên** (~0,4% gallery 123k), giá trị lớn nhất $\cos(e_{\text{ref}}, e_{\text{dist\_max}})$ đã lên tới **0,7461** (cao hơn $\cos(e_{\text{ref}}, e_{\text{target}})$ trung bình!). Chỉ có **57,27%** truy vấn `val` có $\cos(e_{\text{ref}}, e_{\text{gt\_max}}) > \cos(e_{\text{ref}}, e_{\text{dist\_max}})$ trên 500 mẫu — điều này lý giải vì sao khi mở rộng ra toàn bộ gallery 123.403 ảnh, các phương pháp chỉ dựa vào tương đồng ảnh (`Image-only`) bị nhiễu nền áp đảo hoàn toàn.
- **Kiểm định ngưỡng lọc gần trùng lặp `0,92` của bài báo:**
  - Số truy vấn có $\cos(e_{\text{ref}}, e_{\text{target}}) > 0{,}92$ là **0/220** (chỉ có 1 ca $> 0{,}90$ và 5 ca $> 0{,}85$).
  - Số truy vấn có bất kỳ ảnh GT mở rộng nào đạt $\cos(e_{\text{ref}}, e_{\text{gt}}) > 0{,}92$ cũng là **0/220** (chỉ có 2 ca $> 0{,}90$ và 18 ca $> 0{,}85$).
  - Điều này xác nhận bộ lọc loại bỏ ảnh gần trùng lặp ($\cos > 0{,}92$) trong quy trình tạo dữ liệu của Baldrati et al. hoạt động nhất quán và không để lọt cặp "song sinh thị giác" vào `val`.
- **Phân tầng theo `G1–G6` (Hình 6B):** `G1 Attribute/Color` có $\cos(e_{\text{ref}}, e_{\text{target}})$ cao nhất (**0,7424**), trong khi `G3 Background/Spatial` (**0,7249**) và `G5 Negation` (**0,7242**) có độ tương đồng thị giác tổng thể thấp hơn do thay đổi bối cảnh rộng hoặc xóa đối tượng nổi bật.

![Hình học Không gian Thị giác CLIP ViT-B/32 trên tập val](./circo_taxonomy_charts/fig06_visual_embedding_geometry.png)

---

## 6. Giải phẫu Corpus COCO 123k (`unlabeled2017`) & Kiểm toán Vệ sinh Dữ liệu

### 6.1. Phân rã vai trò toàn bộ 123.403 ảnh trong `unlabeled2017`

Khi đối chiếu chéo toàn bộ 123.403 ID ảnh trong `image_info_unlabeled2017.json` với tất cả ID xuất hiện trong `val.json` và `test.json` (Hình 7A):
- **Pure Distractors (Nhiễu nền thuần túy):** **121.500 ảnh (`98,46%`)** không xuất hiện ở bất kỳ vai trò `reference`, `target` hay `gt_img_ids` nào trong dữ liệu công khai. *(Lưu ý: một phần nhỏ trong số này đóng vai trò GT ẩn của tập `test` chưa công bố — ước tính tối đa ~3.708 lượt ảnh).*
- **Ảnh tham gia vào tập công khai (`val` ref/GT + `test` ref):** **1.903 ảnh (`1,54%`)**, phân tách thành:
  - `val GT only`: **886 ảnh**
  - `test Ref only`: **782 ảnh**
  - `val Ref only`: **211 ảnh**
  - **Vai trò kép `test Ref ∩ val GT`:** **15 ảnh** (làm ảnh tham chiếu ở `test` nhưng là đáp án đúng của một truy vấn ở `val`).
  - **Vai trò kép `val Ref ∩ val GT`:** **8 ảnh** (làm ảnh tham chiếu của truy vấn này nhưng là đáp án đúng của một truy vấn khác trong `val`).
  - **Vai trò kép `val Ref ∩ test Ref`:** **1 ảnh** (`185057`).
- **Đặc tính kỹ thuật corpus COCO 123k:** Kích thước ảnh trung bình `577,4 × 484,0 px`, tỷ lệ khung hình trung vị `1,333` (4:3), phân bố qua 7 mã giấy phép Creative Commons (nhiều nhất là license `1`: 34.217 ảnh và `3`: 33.442 ảnh).

![Giải phẫu Corpus COCO 123k và Kiểm toán Vệ sinh Dữ liệu CIRCO](./circo_taxonomy_charts/fig07_corpus_123k_and_hygiene_audit.png)

### 6.2. Kiểm toán 10 Tiêu chí Vệ sinh Dữ liệu (`Dataset Hygiene`)

| Hạng mục kiểm toán | Số ca phát hiện | Đánh giá & Chi tiết định danh |
| :--- | :---: | :--- |
| `reference_img_id ∈ gt_img_ids` (`val`) | **0** | Sạch 100% — không có lỗi tự tham chiếu trong tập đáp án |
| `target_img_id ∉ gt_img_ids` (`val`) | **0** | Sạch 100% — mọi `target_img_id` đều nằm đầu danh sách `gt_img_ids` (`target_not_first_gt = 0`) |
| Trùng lặp phần tử trong `gt_img_ids` (`val`) | **0** | Sạch 100% |
| Ảnh thiếu trong `image_info_unlabeled2017.json` | **0** | 100% ID đều ánh xạ hợp lệ về COCO `unlabeled2017` |
| Lỗi tải / hỏng file / sai lệch kích thước (1.621 ảnh kiểm tra) | **0** | 100% ảnh giải mã hợp lệ (`PIL.Image.verify()`), khớp `width × height` metadata; có **3 ảnh thang xám `mode='L'`** |
| Vượt ngưỡng gần trùng lặp $\cos(e_{\text{ref}}, e_{\text{gt}}) > 0{,}92$ (`val`) | **0** | Tuân thủ đúng ngưỡng lọc `0,92` công bố trong bài báo |
| **Trùng lặp `relative_caption` trong `test`** | **4 câu** | 4 câu lệnh xuất hiện 2 lần trong `test` (kể cả *"is shot in greyscale"*, *"shows a kitchen in the background"*) |
| **Trùng lặp `relative_caption` chéo `val ∩ test`** | **2 câu** | *"is seen from the front"* và *"is shot in greyscale"* xuất hiện ở cả hai split |
| **Trùng lặp cặp `(reference_img_id, relative_caption)`** | **1 cặp** | **`test id=251` và `test id=631`** dùng chung `ref=304135`, `SC="two zebras"`, `RC="are in the same number and in the water"` |
| **Trùng `reference_img_id` giữa `val` và `test`** | **1 ảnh** | **`185057`**: `val id=51` (*"has only one person and is walking away from the camera"*) vs. `test id=558` (*"shows only one person..."*) |
| **Rò rỉ từ nội dung `shared_concept` vào `relative_caption`** | **199** *(19,51%)* | `36/220` (`val`) và `163/800` (`test`) lặp lại từ nội dung của `shared_concept` |

---

## 7. Trực quan hóa Mẫu thật (`Visual Contact Sheet`)

Hình 8 trực quan hóa trực tiếp từ ảnh COCO `unlabeled2017` gồm 1 truy vấn đại diện sạch cho mỗi nhóm **`G1–G6`** (hiển thị ảnh tham chiếu `Ref`, `target_img_id` Pha 1 viền xanh lá, tối đa 3 ảnh mở rộng `Ext GT` Pha 2 viền xanh dương), kèm hàng cuối cùng minh họa ca bất thường **trùng lặp `reference_img_id = 185057`** giữa `val id=51` và `test id=558`:

![Bảng Ảnh Mẫu Thực Tế các nhóm G1-G6 và ca bất thường cross-split](./circo_taxonomy_charts/fig08_qualitative_visual_contact_sheet.png)

---

## 8. Thảo luận, Hạn chế & Phản biện Phương pháp (`Devil's Advocate`)

1. **Giới hạn quan sát của tập `test` (Ẩn Ground Truth):** Vì CIRCO chỉ công bố `gt_img_ids` trên `val` (220 truy vấn) và giữ `test` (800 truy vấn) trên máy chủ chấm điểm, các phân tích về `gt_cohesion`, `target` vs. `ext_gt` và hình học $\cos(e_{\text{ref}}, e_{\text{gt}})$ chỉ phản ánh trực tiếp trên `val`. Tuy nhiên, kiểm định $\chi^2$ trên `G1–G6` ($p = 0{,}1827$) và Mann-Whitney U trên độ dài câu lệnh ($p = 0{,}4705$) cho thấy `val` đại diện tốt về mặt cấu trúc truy vấn cho `test`, ngoại trừ sự chênh lệch nhẹ về độ lớn tập GT (`val` avg `4,16` vs. `test` suy ra `4,635`).
2. **Giới hạn của CLIP ViT-B/32 & 500 mẫu nhiễu nền:** Không gian CLIP ViT-B/32 được chọn để trích xuất embedding phản ánh chuẩn thực hành phổ biến của bài báo gốc (SEARLE B/32), nhưng có thể khác biệt nhẹ về trị số tuyệt đối so với CLIP ViT-L/14 (vốn được tác giả dùng để lọc ngưỡng `0,92` khi tạo dữ liệu). Ngoài ra, phép đo `dist_max` mới lấy mẫu 500 Pure Distractors (`seed=42`); trên toàn bộ 121.500 Pure Distractors, xác suất xuất hiện nhiễu nền gần ảnh gốc hơn GT sẽ còn cao hơn mức `42,73%` quan sát được ở mẫu 500 ảnh.
3. **Tính chủ quan của phân loại đơn nhãn `G1–G6`:** Vì **75,39%** câu lệnh CIRCO là câu ghép chứa nhiều phép biến đổi cùng lúc, việc gán một nhãn chính duy nhất chỉ phục vụ mục đích thống kê phân tầng; khi phân tích sâu hành vi truy xuất, nên sử dụng đồng thời bảng độ phủ đa nhãn (`multi-label`) ở Hình 2B.

---

## 9. Tài liệu Tham khảo (APA 7.0)

- Baldrati, A., Agnolucci, L., Bertini, M., & Del Bimbo, A. (2023). Zero-shot composed image retrieval with textual inversion. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 15338–15347.
- Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. *European Conference on Computer Vision (ECCV)*, 740–755.
- Liu, Z., Rodriguez-Opazo, C., Teney, D., & Gould, S. (2021). Image retrieval on real-life images with pre-trained vision-and-language models. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2125–2134.
- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. *International Conference on Machine Learning (ICML)*, 8748–8763.
- Wu, H., Gao, Y., Guo, X., Al-Halah, Z., Rennie, S., Grauman, K., & Feris, R. (2021). Fashion IQ: A new dataset towards retrieving images by natural language feedback. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11307–11317.
