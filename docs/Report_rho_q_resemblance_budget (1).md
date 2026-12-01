# Ngân sách giống ảnh gốc (ρ_q): ước lượng theo từng truy vấn để gộp ảnh–chữ trong Composed Image Retrieval

*Đề xuất nghiên cứu, nhóm CS203 (PinPoint / CIRR). Bản nháp 2: bổ sung khung toán học và diễn giải công thức. Ký hiệu: **ρ_q** (rho); trong trao đổi trước đó đôi khi viết là "p_q". Trong report này **p(x)** dùng riêng cho phân vị độ giống ảnh của một ứng viên x.*

---

## Tóm tắt

Composed Image Retrieval (CIR) phải cân bằng hai tín hiệu: **ảnh tham chiếu** (giữ chi tiết thị giác) và **câu lệnh** (mô tả thay đổi, tổng quát hoá tốt). Các phương pháp zero-shot phổ biến dùng một hệ số trộn **cố định** cho mọi truy vấn, hoặc coi độ giống ảnh gốc là tín hiệu **đơn điệu** (càng giống càng tốt, hoặc càng giống càng bị phạt). Dữ liệu của nhóm cho thấy cả hai cách đều sai ở một phía:

- Trên PinPoint, mô hình trộn ảnh + chữ trả về **chính ảnh tham chiếu ở hạng 1 trong 64–88% truy vấn**, trong khi khoảng 55% ảnh tham chiếu được gán nhãn hard negative.
- Trên CIRR, ảnh đích thường **rất giống** ảnh tham chiếu, nên kênh có dùng ảnh tốt hơn kênh chỉ dùng chữ.

**Đề xuất.**
- Quy độ giống ảnh gốc của mọi ứng viên về **trục phân vị [0, 1]** bằng hàm phân phối tích luỹ thực nghiệm (empirical CDF) trên gallery.
- Trên trục này, mỗi truy vấn có một **phân vị mục tiêu ρ_q**: ảnh đích *nên* giống ảnh gốc hơn bao nhiêu phần trăm gallery. ρ_q được ước lượng **không cần huấn luyện**.
- ρ_q được dùng làm **prior** trong một điểm kiểu log-posterior: `điểm = khớp-chữ + log π(p(x) | ρ_q)`. Với prior Gauss trên trục phân vị, công thức thưởng ứng viên giống ảnh gốc **đúng mức** và phạt ứng viên **sao chép**.
- Hai cách làm cũ là trường hợp đặc biệt của khung này: trộn với α cố định (ρ hằng số) và định tuyến edit/context ở v3 (ρ ∈ {0, 1}).

Phương pháp không thêm model, mỗi truy vấn tốn O(N log N), và lắp được vào mọi backbone. Trước khi đầu tư, đề xuất đặt **hai cửa kiểm tra rẻ** (mục 7.1); nếu không qua, nhóm chuyển sang hướng báo cáo phân tích.

---

## 1. Bối cảnh và động cơ

### 1.1. Bài toán gộp ảnh–chữ
Truy vấn CIR gồm ảnh tham chiếu `r` và câu lệnh `q`. Ảnh đích phải **thay đổi những gì câu lệnh yêu cầu** và **giữ phần còn lại**. Mức "giữ bao nhiêu" thay đổi rất nhiều giữa các truy vấn:

| Câu lệnh | Ảnh đích so với ảnh gốc |
|---|---|
| "Same dress but in red" | Gần như giống hệt, chỉ khác màu |
| "Make the dog sit on the grass" | Cùng con chó, khác tư thế và bối cảnh |
| "Show an outfit for hiking here" (ảnh gốc là phong cảnh núi) | Một đồ vật khác hẳn |

Một hệ số trộn cố định không thể phục vụ cả ba trường hợp.

### 1.2. Bằng chứng từ thực nghiệm của nhóm

| Quan sát | Số liệu | Nguồn |
|---|---|---|
| Mô hình trộn ảnh + chữ sao chép ảnh gốc | Ảnh tham chiếu ở hạng 1 trong **64–88%** truy vấn (MetaCLIP 2, OpenCLIP, SigLIP late fusion); chỉ dùng chữ: 0–8% | PinPoint, 272 truy vấn |
| Ảnh gốc thường là hard negative | **~55%** ảnh tham chiếu nằm trong danh sách negative của chính truy vấn đó | Toàn bộ PinPoint |
| Thêm ảnh với trọng số cố định làm hỏng truy vấn "khác đồ vật" | LM-CIR: chỉ caption **0.169** so với caption + ảnh (α = 0.5) **0.073** mAP@10; nhóm Context Fit **0.214** so với **0.018** | PinPoint |
| Trên CIRR, ảnh lại có ích | Kênh A (ảnh + chữ) R@1 **25.2**, R@50 **87.4**; kênh C (chỉ chữ) R@1 **23.0**, R@50 **81.8** | CIRR val, 500 truy vấn |
| Module chống sai khó cố định không chuyển giao được | Thêm phạt vào RRF trên CIRR: ΔAvg **−0.70**, CI [−1.55, 0.10] | CIRR val, 500 truy vấn |
| Khoảng trống lớn khi chọn đúng cách cho từng truy vấn | Oracle R@1 trên 9 model **72.6%**, model tốt nhất **48.3%** | CIRR val, 4,181 truy vấn |

Kết luận: **mức phụ thuộc vào ảnh gốc thay đổi theo truy vấn và theo benchmark**. Một cơ chế xử lý đúng cả hai phía đang còn thiếu.

### 1.3. Literature cũng nêu đây là vấn đề mở
Survey *A Survey on Composed Image Retrieval* (Du và cộng sự, ACM TOMM 2025) liệt kê trong các thách thức của zero-shot CIR: tích hợp hiệu quả câu sửa trong khi **vẫn giữ nội dung thị giác của ảnh tham chiếu**. Survey cũng nhận xét nhiều câu lệnh của CIRR bỏ qua nội dung ảnh tham chiếu, nên phương pháp text→ảnh làm tốt trên CIRR. Như vậy, mức dựa vào ảnh gốc khác nhau giữa các dataset.

---

## 2. Công trình liên quan và vị trí của đề xuất

*(Tên phương pháp lấy từ survey TOMM 2025 và hiểu biết của nhóm. Trước khi nộp cần đọc paper gốc và tìm thêm các công trình 2025–2026.)*

| Nhóm | Phương pháp | Liên quan | Khác biệt với ρ_q |
|---|---|---|---|
| Có giám sát, cổng giữ/sửa | **TIRG** (gating + residual) | Học giữ bao nhiêu đặc trưng ảnh gốc | Có giám sát; cổng ẩn, không tường minh |
| Có giám sát, giữ và thay | **TG-CIR** ("retain and replace") | Tách phần giữ và phần thay | Có giám sát; không dùng cho gộp điểm hay phạt sao chép |
| Có giám sát, tách điểm | **ARTEMIS** | Tách điểm ảnh–ảnh và chữ–ảnh | Trọng số được học, không ước lượng theo mức giống |
| Có giám sát, combiner | **CLIP4Cir** | Trộn ảnh/chữ với trọng số động | Có giám sát |
| Training-free, caption hoá | **CIReVL**, **LDRE** | LLM viết caption ảnh đích | Bỏ ảnh khi truy hồi, mất chi tiết thị giác |
| Training-free, phần tăng ngữ nghĩa | **SEIZE** | Ảnh đích không nhất thiết giống nhất với caption | Làm trong không gian chữ; không ước lượng mức giống ảnh gốc |
| Training-free, gộp điểm | **BASIC** | Chuẩn hoá điểm, gộp kiểu AND | Coi giống ảnh gốc luôn có lợi; trọng số cố định |
| Encoder chung | **MagicLens**, **MMRet / BGE-VL** | Câu lệnh điều khiển cách đọc ảnh | Cần pretrain; không xử lý tường minh lỗi sao chép |

**Phần có thể là đóng góp mới** (cần xác nhận bằng tra cứu):
1. Ước lượng **tường minh** mức giống ảnh gốc mong muốn, **không cần huấn luyện**, cho từng truy vấn.
2. Đặt mức giống đó trên **trục phân vị** (không phụ thuộc thang đo của backbone) và dùng làm **prior không đơn điệu**: thưởng giống đúng mức, phạt sao chép.
3. Một khung chung chứa các baseline cũ làm trường hợp đặc biệt (mục 4.2), và được kiểm chứng **chéo benchmark**: PinPoint có hard negative tường minh, CIRR thì không.

Nhóm không khẳng định "giữ bao nhiêu" là ý tưởng mới. ρ_q được trình bày như **phiên bản training-free, tường minh** của ý tưởng giữ/sửa trong TIRG và TG-CIR.

---

## 3. Khung toán học

### 3.1. Ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| `G = {x_1, …, x_N}` | Gallery; mỗi ảnh có embedding chuẩn hoá L2 `e_x ∈ ℝ^d` |
| `e_r` | Embedding ảnh tham chiếu |
| `t_q` | Embedding chữ của truy vấn (trung bình embedding các caption đích) |
| `s_I(x) = cos(e_r, e_x)` | Độ giống **ảnh–ảnh** giữa ứng viên x và ảnh gốc |
| `s_T(x) = cos(t_q, e_x)` | Độ khớp **chữ–ảnh** giữa ứng viên x và mô tả đích |
| `x*` | Ảnh đích (chỉ biết khi có nhãn) |
| `z(·)` | z-score trên gallery của chính truy vấn đó (mục 4.1) |

### 3.2. Đưa độ giống ảnh gốc về trục phân vị

**Định nghĩa.** Gọi μ là phân phối đều trên G (mỗi ảnh có khối lượng 1/N). Phân vị độ giống ảnh của ứng viên x là:

```
p(x) = μ( { y ∈ G : s_I(y) < s_I(x) } ) · N/(N−1)      (bỏ qua bằng nhau)
     = (số ảnh trong kho kém giống ảnh gốc hơn x) / (N − 1)   ∈ [0, 1]
```

**Ý nghĩa.** p(x) là **độ đo của một tập con**: tập dưới mức (sublevel set) gồm mọi ảnh giống ảnh gốc ít hơn x. Nói cách khác, p(x) là giá trị của **hàm phân phối tích luỹ thực nghiệm** F̂_r tại s_I(x):

```
p(x) ≈ F̂_r( s_I(x) ),   với   F̂_r(c) = P_{Y ~ Unif(G)}[ s_I(Y) ≤ c ]
```

Ví dụ: p(x) = 0.95 nghĩa là "x giống ảnh gốc hơn 95% gallery". p(x) = 1 là ảnh giống ảnh gốc nhất (thường chính là ảnh gốc, nếu nó nằm trong kho).

Đây là **biến đổi tích phân xác suất** (probability integral transform). Nếu biến ngẫu nhiên S có CDF liên tục F thì F(S) ~ Uniform[0, 1]. Vì vậy, dù cosine thô có phân phối thế nào, sau biến đổi mọi giá trị đều được trải đều trên [0, 1].

**Bốn tính chất được dùng trong phương pháp:**

| # | Tính chất | Hệ quả |
|---|---|---|
| P1 | **Phân phối đều.** Khi không có điểm bằng nhau, tập `{p(x) : x ∈ G}` chính là lưới `{0, 1/(N−1), …, 1}` | Độ rộng σ = 0.15 luôn có nghĩa là "15% gallery", ở truy vấn nào cũng vậy |
| P2 | **Bất biến với biến đổi đơn điệu.** Với mọi hàm g tăng ngặt, thay s_I bằng g(s_I) không làm đổi p(x) | Đổi CLIP sang SigLIP hay MMRet-CLIP mà thứ tự không đổi thì p không đổi, nên siêu tham số chuyển được giữa backbone |
| P3 | **Phụ thuộc gallery.** μ là phân phối trên chính G | Cùng một p có thể ứng với số ảnh rất khác nhau: 0.002 ≈ 4–5 ảnh trên CIRR (N = 2,297) nhưng ≈ 220 ảnh trên PinPoint (~110K). Ngưỡng ở đuôi nên đặt theo **số ảnh** (mục 4.2, V3) |
| P4 | **Điểm bằng nhau.** Ảnh gần trùng tạo ra các giá trị cosine gần như bằng nhau | Phân phối không còn đều hoàn toàn. Code dùng sắp xếp ổn định (stable sort): các phần tử bằng nhau được trải ra thành nhiều phân vị liền nhau theo thứ tự chỉ số |

*Chứng minh P2 (ngắn gọn):* g tăng ngặt nên `s_I(y) < s_I(x) ⟺ g(s_I(y)) < g(s_I(x))`. Vì thế tập dưới mức không đổi, và độ đo của nó (tức p(x)) cũng không đổi. ∎

**Vì sao không dùng cosine thô.** Cosine ảnh–ảnh thường nằm trong khoảng 0.5–1, còn chữ–ảnh khoảng 0.2–0.3 (*modality gap*). "0.05 cosine" ở truy vấn này có thể là khác biệt lớn, ở truy vấn khác lại không đáng kể. Phân vị loại bỏ vấn đề thang đo này.

### 3.3. ρ_q: phân vị mục tiêu

**Định nghĩa.** Mức giống **thật** của một truy vấn có nhãn là phân vị của ảnh đích:

```
p*(q) = p(x*)
```

**ρ_q** là vị trí ta *muốn* ảnh đích rơi vào trên trục phân vị; **ρ̂_q** là ước lượng của nó khi không có nhãn. Mục tiêu của bộ ước lượng là `ρ̂_q ≈ p*(q)`.

| ρ_q | Diễn giải | Ví dụ |
|---|---|---|
| ≈ 0.99 | Gần như giống hệt ảnh gốc, chỉ đổi một thuộc tính | "same dress but in red" |
| ≈ 0.9 | Cùng đồ vật, đổi đáng kể (tư thế, bối cảnh) | "make the dog sit on the grass" |
| ≈ 0.5 | Giống ảnh gốc ở mức một ảnh ngẫu nhiên trong kho | "an outfit for hiking here" (ảnh gốc là núi) |

**Lưu ý quan trọng:** p(x) và ρ_q **không phải xác suất "x là đáp án đúng"**. Chúng là thứ hạng đã chuẩn hoá theo độ giống với ảnh gốc. Không nên trộn trực tiếp p(x) với P(yes) của critic như thể hai đại lượng cùng loại.

### 3.4. Giả thuyết
- **H1 (tồn tại):** phân phối của p*(q) khác nhau đáng kể giữa loại truy vấn và giữa benchmark (CIRR và PinPoint Swap tập trung gần 1; PinPoint Context Fit trải rộng hơn hoặc thấp hơn).
- **H2 (ước lượng được):** ρ̂_q có quan hệ **đơn điệu** dương với p*(q). Đo bằng tương quan Spearman, vì Spearman chỉ đo quan hệ đơn điệu, đúng với những gì phương pháp cần (mục 4.3).
- **H3 (có ích):** dùng ρ̂_q tốt hơn trọng số cố định tốt nhất trên **cả** PinPoint và CIRR, cùng backbone.
- **H4 (chống sao chép):** chấm theo dải giảm tỉ lệ ảnh gốc / gần trùng ở hạng 1 trên PinPoint mà không giảm điểm CIRR.

---

## 4. Phương pháp

### 4.1. Đưa hai tín hiệu về cùng thang: z-score

```
z(s)(x) = ( s(x) − mean_{y∈G} s(y) ) / ( std_{y∈G} s(y) + 10⁻⁶ )
```

**Ý nghĩa.**
- z là biến đổi **affine** (`a·s + b` với a > 0), nên giữ nguyên thứ tự trong từng tín hiệu. Nó chỉ đổi **đơn vị**: một đơn vị z bằng một độ lệch chuẩn của chính tín hiệu đó trên gallery.
- Nếu cộng cosine thô, `s_I` có độ lệch lớn hơn sẽ lấn át `s_T`. Đó là một nguyên nhân của hiện tượng sao chép ảnh gốc 64–88%. Sau z-score, hệ số β trong các công thức dưới có nghĩa rõ ràng: **"một đơn vị của số hạng prior đáng giá bao nhiêu độ lệch chuẩn của điểm chữ"**.
- Hằng số 10⁻⁶ tránh chia cho 0 khi mọi điểm bằng nhau.

### 4.2. Điểm như một log-posterior

**Mô hình.** Coi việc truy hồi là chọn ứng viên có xác suất hậu nghiệm cao nhất:

```
log P(x = x* | q, r)  =  log P(mô tả đích | x)  +  log π(x | r, ρ_q)  +  hằng số
                         └──── khớp chữ ────┘     └─ prior về độ giống ảnh gốc ─┘
```

Ta xấp xỉ số hạng khớp chữ bằng `z(s_T)(x)`. Đây là một giả định: z(s_T) tỉ lệ với log-likelihood, sai khác một "nhiệt độ" được hấp thụ vào β. Mọi biến thể dưới đây đều có dạng:

```
score(x) = z(s_T)(x) + β · log π(x | ρ)
```

Các biến thể chỉ khác nhau ở **hình dạng của prior π**.

#### V1: nghiêng mũ (prior đơn điệu)

```
log π_V1(x) = ρ · z(s_I)(x)       ⇒    score = z(s_T) + β·ρ·z(s_I)
```

- π ∝ exp(βρ·z(s_I)): prior **luôn ưu tiên ứng viên giống ảnh gốc hơn**, chỉ mạnh hay yếu tuỳ ρ.
- **Trường hợp đặc biệt:**
  - Late fusion α cố định, `cos(norm(α·t + (1−α)·e_r), e_x)`, tỉ lệ với `α·s_T + (1−α)·s_I`. Đó là V1 với **ρ hằng số** cho mọi truy vấn (khác ở chỗ không có z-score).
  - Định tuyến edit/context của v3 là V1 với **ρ ∈ {1, 0}**: edit thì thêm ảnh, context thì bỏ ảnh.
- **Hạn chế:** V1 không diễn tả được ý "giống, nhưng *không quá* giống". Với ρ > 0, ảnh gốc (có s_I lớn nhất) luôn được cộng nhiều nhất.

#### V2: dải Gauss trên trục phân vị (prior không đơn điệu)

```
log π_V2(x) = −( (p(x) − ρ) / σ )²      ⇒    score = z(s_T) − β·( (p(x) − ρ)/σ )²
```

- π ∝ exp(−β(p − ρ)²/σ²) là một **Gauss (bị chặn trong [0, 1]) có tâm ρ** trên trục phân vị. Prior này đạt **cực đại tại p = ρ** và giảm dần về hai phía.
- Ứng viên vừa quá ít giống ảnh gốc (sai đồ vật), vừa quá giống (sao chép ảnh gốc) đều bị trừ điểm.
- **σ** là độ rộng dải, tính bằng phân vị (P1: σ = 0.15 là 15% gallery). **β/σ²** là độ cong của "thung lũng" điểm.

Mức phạt khi lệch tâm d = |p(x) − ρ|, với β = 1 và σ = 0.15:

| d | Phạt (đơn vị độ lệch chuẩn của điểm chữ) | Diễn giải |
|---|---|---|
| 0.05 | 0.11 | Gần như không ảnh hưởng |
| 0.15 | 1.00 | Ngang một độ lệch chuẩn khớp chữ |
| 0.30 | 4.00 | Gần như loại khỏi top |

Nghĩa là một ứng viên lệch dải 0.3 phải khớp chữ hơn khoảng 4 độ lệch chuẩn mới bù được.

#### V3: dải + vùng sao chép (prior hỗn hợp)

```
score = z(s_T) − β·( (p(x) − ρ)/σ )² − κ · 1[ x ∈ NN_k(r) ]      (chỉ khi ρ̂ < 0.97)
```

- `NN_k(r)` là k ảnh giống ảnh gốc nhất, kể cả chính ảnh gốc nếu nó nằm trong kho.
- Đây là prior hỗn hợp: dải Gauss, cộng thêm một **vùng cấm** ở đỉnh trục phân vị, nơi các bản sao và ảnh gần trùng tập trung. Trên PinPoint, ảnh gốc thường là hard negative, nên vùng này hầu như không bao giờ chứa ảnh đích.
- **Đặt theo k ảnh thay vì theo phân vị** để không phụ thuộc kích thước gallery (P3): k = 3 có nghĩa như nhau trên CIRR và PinPoint.
- **Điều kiện tắt ρ̂ ≥ 0.97:** khi truy vấn thật sự cần ảnh gần giống hệt (ví dụ chỉ đổi màu), ảnh đích có thể nằm trong NN_k(r), nên không được phạt.

#### So sánh hình dạng điểm theo p(x) (giữ z(s_T) cố định)

```
 điểm   V1 (ρ>0)                  V2 (tâm ρ)                V3 (tâm ρ + vùng sao chép)
  ▲         ___/                      _                         _
  │      __/                         / \                       / \
  │   __/                           /   \                     /   \
  │__/                          ___/     \___             ___/     \__|
  └──────────────────▶ p     ─────────ρ──────▶ p       ─────────ρ────┘▶ p
     tăng đơn điệu,              cực đại tại ρ             cực đại tại ρ, rơi
     ảnh gốc luôn có lợi                                   mạnh ở top-k (gần trùng)
```

### 4.3. Ước lượng ρ̂_q (không cần nhãn)

#### E1: từ caption (khuyến nghị cho pipeline gọn)

VLM viết caption ảnh tham chiếu `c_r`; parser đã có caption ảnh đích `c_t`. Tính:

```
c_q  = cos( t(c_t), t(c_r) )                          độ giống của cặp caption
ρ̂_q = F̂_pool(c_q) = #{ i ∈ TUNE : c_i < c_q } / |TUNE|
```

- **Ý nghĩa:** "cặp caption của truy vấn này giống nhau hơn bao nhiêu phần trăm các cặp caption trong tập TUNE". Ví dụ "a red silk dress" và "a blue silk dress" rất giống nhau nên ρ̂ cao; "a hiking outfit" và "a snowy mountain trail" khác nhau nên ρ̂ thấp.
- **Giả định ngầm:** có một hàm **đơn điệu tăng** h sao cho `p*(q) ≈ h(c_q) + nhiễu`. Ta không cần biết h, chỉ cần nó đơn điệu, vì cả ρ̂ và p* đều là phân vị. Đây chính là điều tương quan Spearman ở cửa kiểm tra 2 đo.
- **Hai độ đo tham chiếu khác nhau:** ρ̂ (E1) là phân vị trên **tập các cặp caption ở TUNE**; p* là phân vị trên **gallery của từng truy vấn**. Nếu phân phối của p* lệch hẳn về một phía (ví dụ trên CIRR p* tập trung gần 1), ρ̂ phân phối đều sẽ đặt tâm dải sai, dù thứ tự đúng. Bước hiệu chỉnh dưới đây xử lý chuyện này.

**Hiệu chỉnh (tuỳ chọn, dùng nhãn TUNE).** Tìm hàm không giảm f sao cho `f(ρ̂) ≈ p*`. Hai cách:
- **Isotonic regression:** `min_f Σ_{i∈TUNE} ( f(ρ̂_i) − p*_i )²` với ràng buộc f không giảm. Đây là bình phương tối thiểu dưới ràng buộc đơn điệu, giải bằng thuật toán PAV.
- **Khớp phân vị (quantile matching):** `f = F̂_{p*}^{-1}`. Nếu ρ̂ đúng thứ tự thì ánh xạ phân vị thứ u của ρ̂ sang phân vị thứ u của phân phối p* trên TUNE.

Bản hoàn toàn training-free dùng f là hàm đồng nhất. Báo cáo cả hai, ghi rõ bản hiệu chỉnh đã dùng nhãn của TUNE.

#### E2: từ truy vấn ghép (chỉ dùng với encoder chung)

```
ρ̂_q = phân vị của ảnh gốc r dưới truy vấn ghép:   ρ̂_q = F̂_q( cos(q_ghép, e_r) )
```

**Vì sao E2 suy biến với late fusion.** Với `q = norm(a·t + b·e_r)` (a, b > 0):

```
cos(q, e_x) ∝ a·s_T(x) + b·s_I(x)
tại x = r:     a·s_T(r) + b·1        (s_I(r) = 1, cực đại)
x khác:        a·s_T(x) + b·s_I(x),  thường s_I(x) ≲ 0.8 và s_T ∈ [0.2, 0.3]
```

Số hạng `b·s_I` có biên độ lớn hơn nhiều so với `a·s_T`. Vì vậy, chỉ cần b không quá nhỏ, ảnh gốc gần như luôn đứng đầu, ρ̂ ≈ 1 với mọi truy vấn và không mang thông tin gì. Nếu b rất nhỏ, ρ̂ chỉ còn phản ánh s_T(r), tức tín hiệu chỉ có chữ. Đây cũng chính là cơ chế gây ra hiện tượng sao chép ảnh gốc 64–88%. Với encoder chung (MMRet-MLLM, BGE-VL-MLLM), câu lệnh điều khiển cách mã hoá ảnh, nên E2 có thể mang thông tin.

#### E3: hỏi parser

Thêm trường `"resemblance": "near-identical" | "same item, changed" | "different item"` và ánh xạ sang ba mức ρ:
- training-free: dùng giá trị cố định {0.99, 0.9, 0.5} theo bảng mục 3.3;
- có hiệu chỉnh: mỗi mức là trung bình của p* trong lớp đó trên TUNE.

Dễ diễn giải, nhưng phụ thuộc chất lượng VLM, và độ phân giải thô (chỉ 3 mức).

### 4.4. Siêu tham số và ý nghĩa

| Tham số | Ý nghĩa | Giá trị khởi đầu | Chọn trên |
|---|---|---|---|
| β | Trọng số prior so với khớp chữ (đơn vị độ lệch chuẩn) | 1.0 | TUNE |
| σ | Độ rộng dải trên trục phân vị (phần trăm gallery) | 0.15 | TUNE |
| κ | Mức phạt vùng sao chép (đơn vị độ lệch chuẩn) | 2.0 | TUNE |
| k | Số ảnh gần ảnh gốc nhất coi là "sao chép" | 3 | TUNE |
| ngưỡng tắt | ρ̂ tối thiểu để tắt phạt sao chép | 0.97 | Cố định hoặc TUNE |

### 4.5. Lắp vào pipeline và chi phí
ρ_q **thay thế** cách gộp của kênh A, không thêm kênh mới:
1. Parser (đã có) cho `c_t`; thêm một lượt caption ảnh tham chiếu `c_r` (VLM 3B, có cache).
2. Tính ρ̂_q theo E1 (hoặc E2/E3), hiệu chỉnh nếu dùng.
3. Chấm toàn gallery theo V1/V2/V3, đưa vào RRF có trọng số với kênh caption C (hoặc dùng trực tiếp làm danh sách cuối).
4. Critic (tuỳ chọn) giữ nguyên.

**Chi phí:** E1 thêm một lượt caption cho mỗi ảnh tham chiếu. Mỗi truy vấn cần hai tích ma trận–vector O(Nd) và một lần sắp xếp O(N log N) để tính phân vị. Không thêm model mới.

---

## 5. Cài đặt

### 5.1. Lõi tính toán (numpy)
```python
import numpy as np

def zscore(s):
    return (s - s.mean()) / (s.std() + 1e-6)

def percentiles(s):
    # p(x): CDF thực nghiệm trên chính mảng s (0 = thấp nhất, 1 = cao nhất); bằng nhau xếp theo chỉ số (P4)
    r = np.empty(len(s)); r[np.argsort(s, kind="stable")] = np.arange(len(s))
    return r / max(len(s) - 1, 1)

def rho_from_captions(t_target, t_ref, tune_pool):
    # E1: F̂_pool(c_q), tune_pool = mảng các giá trị cos(cặp caption) trên TUNE
    return float((tune_pool < float(t_target @ t_ref)).mean())

def rho_from_composed(q_comp, G, ref_idx):
    # E2: phân vị của ảnh gốc dưới truy vấn ghép (chỉ dùng với encoder chung)
    return float(percentiles(G @ q_comp)[ref_idx])

def rho_scores(G, t_q, e_ref, rho, variant="band_copy", beta=1.0, sigma=0.15, kappa=2.0, copy_k=3,
               copy_off_above=0.97):
    st, si = G @ t_q, G @ e_ref
    if variant == "weight":                                    # V1: nghiêng mũ
        return zscore(st) + beta * rho * zscore(si)
    p = percentiles(si)
    s = zscore(st) - beta * ((p - rho) / sigma) ** 2           # V2: dải Gauss tâm rho
    if variant == "band_copy" and rho < copy_off_above:        # V3: vùng sao chép = k ảnh gần ảnh gốc nhất
        s[np.argsort(-si, kind="stable")[:copy_k]] -= kappa
    return s
```

Nếu dùng hiệu chỉnh isotonic: `from sklearn.isotonic import IsotonicRegression; f = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(rho_tune, pstar_tune)`, rồi `rho = f.predict(rho_raw)`.

### 5.2. Gắn vào notebook CIRR (dùng hàm có sẵn của khung)
Khung CIRR đã có `rank_from_scores(S, queries)` (loại ảnh tham chiếu, lấy top-50, xếp 5 ảnh của image set theo điểm của chính truy vấn) và `record_results(...)`. Vì V2/V3 phi tuyến (không gói được vào một vector truy vấn), nhóm tính ma trận điểm rồi xếp hạng trực tiếp:
```python
def run_rho(name, G, T, E_ref, rhos, queries, variant, **kw):
    # G: gallery (N×d); T, E_ref: embedding chữ và ảnh tham chiếu theo thứ tự `queries`; rhos: ρ̂ của từng truy vấn
    S = np.stack([rho_scores(G, T[i], E_ref[i], rhos[i], variant, **kw) for i in range(len(queries))])
    res = rank_from_scores(S, queries)
    return record_results(name, "combined", res, dict(variant=variant, **kw), queries=queries)
```
Gallery CIRR val có 2,297 ảnh, nên ma trận điểm cho 4,181 truy vấn chỉ khoảng 38 MB (float32). Với gallery đầy đủ của PinPoint (~110K ảnh) phải tính theo lô, không giữ cả ma trận.

### 5.3. Tự kiểm tra (không cần GPU)
```python
rng = np.random.default_rng(0); s = rng.normal(size=1000)
assert np.allclose(np.sort(percentiles(s)), np.linspace(0, 1, 1000))   # P1: phân vị phủ đều [0, 1]
assert np.allclose(percentiles(s), percentiles(np.exp(3 * s)))         # P2: bất biến với biến đổi đơn điệu

G = np.eye(5); e_ref = G[0]; t = np.ones(5) / np.sqrt(5)
assert percentiles(G @ e_ref)[0] == 1.0                                # chính ảnh gốc giống nhất
assert np.argmax(rho_scores(G, t, e_ref, 0.2, "band_copy")) != 0       # ρ thấp: ảnh gốc không đứng đầu
assert np.argmax(rho_scores(G, t, e_ref, 1.0, "band")) == 0            # ρ = 1: ưu tiên ảnh giống nhất
assert np.argmax(rho_scores(G, t, e_ref, 0.99, "weight")) == 0         # V1 luôn ưu tiên ảnh gốc khi ρ > 0
```

---

## 6. Dữ liệu và chỉ số

| Benchmark | Vai trò | Chỉ số |
|---|---|---|
| **PinPoint** (gallery `pool`, tập query của nhóm) | Miền gốc; có hard negative tường minh | mAP@10, NegRecall@10, ling_sens, **tỉ lệ ảnh gốc ở hạng 1** |
| **CIRR val** (4,181 truy vấn) | Khác miền; ảnh đích rất giống ảnh gốc | R@1/5/10/50, Rs@1/2/3, Avg |
| **CIRCO val** (khuyến nghị) | Khác miền; nhiều đáp án mỗi truy vấn, ít false negative | mAP@K |
| **FashionIQ** (tuỳ chọn) | Gần miền PinPoint; câu sửa ngắn | R@10/R@50 theo loại |

**Chỉ số cho riêng bộ ước lượng ρ̂:**
- Spearman ρ_s(ρ̂, p*): mức đơn điệu, đúng thứ cần cho H2.
- MAE = mean |f(ρ̂) − p*|: sai số vị trí tâm dải, sau hiệu chỉnh.
- **Tỉ lệ thu hẹp khoảng cách oracle:** `G = (M(ρ̂) − M(cố định tốt nhất)) / (M(ρ*) − M(cố định tốt nhất))`, với M là chỉ số chính và ρ* = p* (oracle). G = 0 nghĩa là ρ̂ không giúp gì; G = 1 nghĩa là ρ̂ tốt ngang oracle.

**Tách TUNE/HELD-OUT:** PinPoint theo **ý định** (cùng ảnh + cùng tập ảnh đúng); CIRR theo **ảnh tham chiếu / image set**. Mọi siêu tham số và hàm hiệu chỉnh chỉ được khớp trên TUNE.

---

## 7. Thiết kế thí nghiệm

### 7.1. Hai cửa kiểm tra trước khi build (go/no-go)
| Cửa | Cách làm | Qua khi | Chi phí |
|---|---|---|---|
| **1. Dư địa** | Oracle 2 kênh (ảnh+chữ so với chỉ chữ) trên CIRR 500 truy vấn và PinPoint, từ JSON xếp hạng đã lưu | Oracle cao hơn kênh tốt nhất **vài điểm** R@1 / mAP@10 trở lên | Vài phút trên CPU |
| **2. Tín hiệu** | (a) Vẽ phân phối p*(q) theo benchmark và loại truy vấn (H1). (b) Spearman giữa ρ̂_q (E1/E2/E3) và p*(q) trên TUNE (H2) | (a) Phân phối khác nhau rõ rệt; (b) Spearman từ khoảng 0.3 trở lên, CI không chứa 0, trên cả hai benchmark | Một lần encode (đã có cache) + caption ảnh tham chiếu |

Ngưỡng do nhóm đề xuất để ra quyết định; cần chốt **trước khi** xem kết quả. Biểu đồ ở 2(a) có giá trị phân tích dù kết quả ra sao. Có thể chạy thêm "V2 với ρ = p* oracle" ngay ở bước này: nếu ngay cả oracle cũng không vượt baseline thì hình dạng prior (dải Gauss) sai, không cần cải thiện bộ ước lượng.

### 7.2. Thí nghiệm chính
Cùng backbone (CLIP ViT-L/14; lặp lại với SigLIP và MMRet-CLIP):

| Nhóm | Cấu hình |
|---|---|
| Baseline | Chỉ ảnh; chỉ chữ; late fusion α cố định (tune trên TUNE); V1 với ρ hằng số (z-score + β cố định); định tuyến edit/context (V1, ρ ∈ {0, 1}); gộp kiểu tích + Harris (theo BASIC) |
| Tham chiếu | Encoder chung MMRet-CLIP / MMRet-MLLM (để định vị, không phải đối thủ trực tiếp) |
| **Đề xuất** | V1, V2, V3 × bộ ước lượng E1 / E2 / E3, có/không hiệu chỉnh |
| Cận trên | V1/V2/V3 với **ρ oracle** = p*(q) thật |

**Câu hỏi được trả lời:** đề xuất có vượt baseline tốt nhất trên **cả hai** benchmark không (H3)? Tỉ lệ thu hẹp khoảng cách oracle G là bao nhiêu? Tỉ lệ sao chép trên PinPoint giảm bao nhiêu, và điểm CIRR có giảm không (H4)?

### 7.3. Ablation
- Bộ ước lượng: E1 / E2 / E3; có và không hiệu chỉnh.
- Hình dạng prior: V1 (đơn điệu) / V2 (Gauss) / V3 (Gauss + vùng sao chép); độ rộng σ; k và κ.
- Backbone: CLIP-L, SigLIP, MMRet-CLIP (kiểm tra P2 trên thực tế: siêu tham số tune trên một backbone có chuyển được sang backbone khác không).
- Theo loại truy vấn: PinPoint (Swap, Context Fit, Composition, Negation…), CIRR (nhóm theo từ khoá).

### 7.4. Thống kê
- Paired cluster bootstrap (5,000 lần) theo ý định (PinPoint) hoặc image set (CIRR), CI 95% của chênh lệch.
- Hiệu chỉnh nhiều phép so sánh bằng Holm.
- Báo cáo effect size, kể cả kết quả âm.

---

## 8. Tiêu chí thành công và các kết quả có thể xảy ra

| Kết quả | Diễn giải | Hướng đi |
|---|---|---|
| Qua cả hai cửa, H3 và H4 đúng | ρ_q là đóng góp chính | Viết bài quanh ρ_q; pipeline còn lại là giàn giáo |
| Cửa 2(a) qua, 2(b) không qua | Hiện tượng có thật nhưng chưa ước lượng được | Báo cáo như **phát hiện phân tích** (cận trên ρ oracle cho thấy dư địa); ước lượng tốt hơn là hướng tương lai |
| ρ oracle cũng không vượt baseline | Hình dạng prior sai, không phải lỗi ước lượng | Thử prior khác (ví dụ chỉ có vùng sao chép) hoặc dừng |
| Cửa 1 không qua | Dư địa quá nhỏ | Dừng hướng này; chuyển sang bài phân tích (sao chép ảnh gốc, đánh đổi giữa benchmark, late fusion so với encoder chung) |
| H3 đúng ở một benchmark, sai ở benchmark kia | Chưa tổng quát | Báo cáo trung thực theo từng benchmark; phân tích loại truy vấn nào hưởng lợi |

---

## 9. Rủi ro và hạn chế
- **Trùng ý tưởng:** cổng giữ/sửa có giám sát (TIRG, TG-CIR) đã tồn tại. Đóng góp phải được nêu chính xác: training-free, tường minh, trên trục phân vị, gắn với lỗi sao chép, kiểm chứng chéo benchmark. Cần tra cứu thêm 2025–2026.
- **Giả định log-likelihood:** coi z(s_T) là log-likelihood (sai khác nhiệt độ) chỉ là xấp xỉ; nếu khớp chữ được hiệu chỉnh kém, β tune trên TUNE có thể không chuyển giao.
- **Phụ thuộc gallery (P3):** phân vị đổi nghĩa khi gallery đổi kích thước hoặc thành phần. σ tính theo phân vị nên vẫn ổn ở phần giữa trục, nhưng đuôi trên phải đặt theo số ảnh (k).
- **E2 suy biến với backbone late fusion** (mục 4.3). Không có encoder chung thì chỉ còn E1/E3, phụ thuộc VLM.
- **Hai độ đo tham chiếu khác nhau ở E1:** đúng thứ tự nhưng lệch tâm nếu không hiệu chỉnh.
- **Caption bị bịa** làm E1 sai (đã gặp ở các phiên bản LM-CIR trước).
- **Phân vị bị nhiễu** khi gallery nhỏ (CIRR val 2,297 ảnh): một bước phân vị là 1/2,296 ≈ 0.0004, đủ mịn, nhưng phân phối của p* ước lượng từ 500 truy vấn còn rộng.
- **Phạt sao chép có thể phạt oan** khi ảnh đích thật sự gần trùng ảnh gốc; vì vậy V3 có ngưỡng tắt.
- **Giới hạn của chỉ số:** CIRR nhiều false negative; PinPoint dùng gallery thu gọn. Nên kiểm tra lại trên CIRCO.

---

## 10. Kế hoạch thực hiện
1. **Sửa lỗi Rs@K dùng chung** trong cell LM-CIR của notebook CIRR, để mọi so sánh trên CIRR hợp lệ.
2. **Cửa 1:** oracle 2 kênh từ JSON đã lưu (CPU).
3. **Cửa 2:** caption ảnh tham chiếu (VLM 3B, có cache); tính p*(q) và ρ̂_q; vẽ phân phối; tính Spearman; chạy V2 với ρ oracle.
4. Nếu qua: cài V1–V3 bằng `run_rho` (mục 5.2), tune trên TUNE, báo cáo trên HELD-OUT cho CIRR và PinPoint.
5. Mở rộng sang CIRCO; ablation theo backbone.
6. Viết bài: phần phân tích (mục 1.2 và cửa 2a) trước, rồi phương pháp và kết quả.

---

## Tài liệu tham khảo (cần kiểm tra lại thông tin xuất bản trước khi trích)
- L. Du, S. Deng, Y. Li, J. Li, Q. Tian. *A Survey on Composed Image Retrieval.* ACM TOMM 21(7), 2025. doi:10.1145/3723879.
- R. Mahadev và cộng sự. *PinPoint: Evaluation of Composed Image Retrieval with Explicit Negatives, Multi-Image Queries, and Paraphrase Testing.* arXiv:2603.04598, 2026.
- Z. Liu và cộng sự. *Image Retrieval on Real-life Images with Pre-trained Vision-and-Language Models* (CIRR). ICCV 2021.
- N. Vo và cộng sự. *Composing Text and Image for Image Retrieval* (TIRG). CVPR 2019.
- TG-CIR; ARTEMIS; CLIP4Cir (combiner); SEIZE; CIReVL; LDRE; MagicLens; MegaPairs (MMRet / BGE-VL); BASIC (arXiv:2510.25387); OSCAR (arXiv:2602.08603): xem trích dẫn đầy đủ trong survey TOMM 2025 và paper gốc.
- Kiến thức nền: probability integral transform; isotonic regression (thuật toán PAV); quantile matching.
