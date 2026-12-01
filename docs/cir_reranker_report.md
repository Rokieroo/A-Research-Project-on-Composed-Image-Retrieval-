# Báo Cáo Thiết Kế Kiến Trúc: Pipeline Reranker Khử Thiên Kiến Cho Composed Image Retrieval (CIR)

> **Phạm vi tài liệu:** Tài liệu đặc tả kỹ thuật (Technical Design Report) cho pipeline reranking top-$K$ ($K = 30$) ứng viên trong bài toán **Composed Image Retrieval (CIR)**, dựa trên kiến trúc kết hợp **Anchored Sliding Window**, **Shuffled / Derangement Permutation Debiasing**, **Logit Calibration**, **Entropy & JSD Early-Exit Gating**, và **Joint Plackett-Luce / Bradley-Terry Global MLE**.

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Trong bài toán **Composed Image Retrieval (CIR)**, một truy vấn $q = (I_r, t_m)$ bao gồm một ảnh tham chiếu $I_r$ (reference image) và một văn bản mô tả thay đổi $t_m$ (modification text). Bộ truy hồi giai đoạn đầu (first-stage retriever, thường là mô hình dual-encoder như CLIP/BLIP hoặc bi-encoder đa phương thức) trả về danh sách top-$K$ ($K = 30$) ảnh ứng viên $\mathcal{C} = \{c_1, c_2, \dots, c_{30}\}$ kèm vector điểm gốc $\mathbf{r} = (r_1, \dots, r_{30})$.

Việc sử dụng **Multimodal Large Language Models (MLLMs)** để rerank trực tiếp tập top-$30$ giúp nắm bắt tốt hơn các biến đổi thị giác tinh tế (fine-grained visual edits, thuộc tính, bố cục, phủ định). Tuy nhiên, triển khai MLLM reranker trực tiếp trên 30 ảnh cùng lúc gặp 4 rào cản cốt lõi. Bảng dưới đây tổng hợp các thách thức và quyết định kiến trúc đã được chốt:

| Thách thức cốt lõi | Nguyên nhân kỹ thuật | Giải pháp thiết kế đã chốt |
| :--- | :--- | :--- |
| **1. Giới hạn ngữ cảnh & suy giảm chú ý (Context Dilution)** | Đưa đồng thời 30 ảnh vào prompt khiến MLLM quá tải token thị giác, dễ bị "lost-in-the-middle" và tăng mạnh chi phí suy luận. | **Anchored Sliding Window** ($w \approx 5\text{--}6$): chia top-$30$ thành các cửa sổ nhỏ gối đầu, giữ lại ứng viên mạnh nhất làm **mỏ neo (anchor)** liên kết xuyên cửa sổ. |
| **2. Thiên kiến vị trí & lân cận (Position & Neighbor Bias)** | MLLM có xu hướng ưu tiên slot đầu/cuối (primacy/recency) và bị nhiễu tương phản thị giác từ các ảnh đứng cạnh nhau. | **Hoán vị xáo trộn / Derangement** (thay vì dịch vòng thuần túy), đồng thời xáo trộn cả vị trí của ứng viên mỏ neo trong cửa sổ mới. |
| **3. Logit quá tự tin & chi phí hoán vị cao** | Softmax trên logit thô thường có phân phối quá nhọn (overconfident), gây đánh giá sai độ bất định; chạy đủ $M_{\max}$ hoán vị cho mọi cửa sổ rất tốn kém. | **Logit Calibration** (Temperature Scaling $\tilde{z}_i = z_i / \tau$) kết hợp **Early-Exit & Gating** sau tối thiểu 2 lượt hoán vị ($M_{\min} = 2$) dựa trên $\hat{H}(\bar{p})$ và $\text{JSD}$; fallback trộn điểm với retriever gốc khi bất định kéo dài. |
| **4. Điểm cục bộ không đồng nhất giữa các cửa sổ** | Xếp hạng hoặc xác suất trong từng cửa sổ chỉ có tính tương đối cục bộ, không thể so sánh trực tiếp giữa hai cửa sổ khác nhau. | **Ước lượng điểm ẩn toàn cục đồng thời (Joint Global MLE/MAP)** $\mathbf{s} = (s_1, \dots, s_{30})$ bằng **Plackett-Luce / Bradley-Terry** trên toàn bộ quan sát từ các cửa sổ. |

---

## 2. Tổng Quan Kiến Trúc Pipeline (System Architecture)

Pipeline vận hành theo hai pha rõ rệt: **(Pha A)** Thu thập bằng chứng xác suất đa góc nhìn trên từng cửa sổ cục bộ với cơ chế dừng sớm thích ứng, và **(Pha B)** Giải bài toán tối ưu toàn cục để khôi phục thứ hạng nhất quán cho cả 30 ứng viên.

```mermaid
flowchart TD
    Q["Truy vấn CIR q = (I_r, t_m) + Top-30 từ First-Stage Retriever"] --> WIN["1. Anchored Sliding Window Scheduler (w = 5..6, anchor a >= 1)"]
    WIN --> PERM["2. Permutation Scheduler (Shuffled / Derangement pi_1..pi_m, xáo trộn cả Anchor)"]
    PERM --> MLLM["3. MLLM Listwise/Setwise Scorer -> Raw Logits z^(b,m)"]
    MLLM --> CAL["4. Logit Calibration: Temperature Scaling z_tilde = z / tau -> p^(b,m)"]
    CAL --> MINCHECK{"m >= 2 (M_min = 2)?"}
    MINCHECK -- "Chưa (m = 1)" --> PERM
    MINCHECK -- "Rồi (m >= 2)" --> GATE{"5. Early-Exit Gate: H_hat(p_bar) <= tau_ent VÀ JSD_hat <= tau_jsd?"}
    GATE -- "Đạt ngưỡng (Tự tin & Nhất quán)" --> ACC["Chấp nhận cửa sổ b (Early-Exit, trọng số gamma_b = 1.0)"]
    GATE -- "Chưa đạt & m < M_max" --> PERM
    GATE -- "Chưa đạt & m = M_max" --> UNCERT["Đánh dấu bất định cao (giảm trọng số gamma_b, bật cờ Fallback)"]
    ACC --> ANCHOR["Chọn Anchor mới cho cửa sổ b+1 từ p_bar^(b)"]
    UNCERT --> ANCHOR
    ANCHOR -.->|"Lặp tới cửa sổ cuối B"| WIN
    ACC --> MLE["6. Joint Global Score Estimation: Plackett-Luce / Bradley-Terry MAP -> s = (s_1..s_30)"]
    UNCERT --> MLE
    MLE --> FUSE["7. Uncertainty-Aware Retriever Fallback Fusion (s_PL với r gốc)"]
    FUSE --> OUT["Danh sách Top-30 Reranked cuối cùng"]
```

---

## 3. Thiết Kế Chi Tiết Từng Thành Phần

### 3.1. Cửa Sổ Trượt Có Mỏ Neo (Anchored Sliding Window) Cho Top-30

#### Cấu trúc phân hoạch cửa sổ

Thay vì đánh giá toàn bộ $K = 30$ ảnh trong một lần gọi MLLM, tập ứng viên được duyệt tuần tự qua $B$ cửa sổ có kích thước cố định $w \in \{5, 6\}$, với $a \ge 1$ phần tử mỏ neo (anchor) được giữ lại từ cửa sổ trước sang cửa sổ kế tiếp. Số lượng cửa sổ cần xử lý là:

$$B = 1 + \left\lceil \frac{K - w}{w - a} \right\rceil$$

Bảng thông số cụ thể cho $K = 30$:

| Kích thước cửa sổ ($w$) | Số mỏ neo ($a$) | Số ứng viên mới/bước ($w - a$) | Tổng số cửa sổ ($B$) | Ghi chú phân bố ứng viên |
| :---: | :---: | :---: | :---: | :--- |
| $6$ | $1$ | $5$ | $6$ | Cửa sổ 1: 6 ảnh; Cửa sổ 2–5: 1 anchor + 5 ảnh mới; Cửa sổ 6: 1 anchor + 4 ảnh mới (có thể pad thêm 1 anchor phụ để giữ $w=6$). |
| $5$ | $1$ | $4$ | $8$ | Cửa sổ 1: 5 ảnh; Cửa sổ 2–7: 1 anchor + 4 ảnh mới; Cửa sổ 8: 1 anchor + 1 ảnh mới (nên pad thêm 3 anchor phụ). |
| $6$ | $2$ | $4$ | $7$ | Tăng độ kết nối đồ thị so sánh (2 cầu nối giữa hai cửa sổ liên tiếp), giảm rủi ro suy biến thang điểm. |

#### Hướng trượt và cơ chế chọn Mỏ Neo

- **Hướng trượt (Sweep Direction):**
  - *Top-down* (từ rank $1 \rightarrow 30$): Khởi đầu bằng nhóm ứng viên mạnh nhất từ retriever gốc, sớm tìm ra ứng viên mỏ neo chất lượng cao để làm thước đo chuẩn cho phần đuôi.
  - *Bottom-up* (từ rank $30 \rightarrow 1$): Giống cơ chế tournament đẩy ứng viên tốt lên dần đầu bảng; tuy nhiên nếu MLLM yếu ở phần đuôi, điểm neo ban đầu kém ổn định hơn. Khuyến nghị mặc định là **Top-down** (hoặc 1 pass Top-down nếu dùng Joint MLE toàn cục).
- **Chọn mỏ neo sau khi khử thiên kiến:** Mỏ neo $c_{\text{anchor}}^{(b)}$ chuyển từ cửa sổ $W_b$ sang $W_{b+1}$ **không được chọn sau lượt hoán vị đầu tiên**, mà chỉ được chọn **sau khi cửa sổ $W_b$ hoàn tất gating**, dựa trên xác suất trung bình đã hiệu chỉnh $\bar{p}^{(b)}$:
  $$c_{\text{anchor}}^{(b)} = \arg\max_{i \in W_b} \bar{p}_i^{(b)}$$
- **Bắt buộc xáo trộn vị trí của mỏ neo:** Trong cửa sổ mới $W_{b+1}$, mỏ neo không được ghim cố định ở vị trí đầu tiên (slot 1). Vị trí của nó phải tham gia đầy đủ vào lịch trình hoán vị $\pi_m$ như các ứng viên mới. Nếu mỏ neo luôn nằm ở slot 1, primacy bias của MLLM sẽ cộng thêm một phần dư hệ thống $\delta_{\text{pos}=1}$ vào logit của mỏ neo, làm sai lệch cầu nối thang điểm (scale bridge) khi giải MLE toàn cục.

#### Tính liên thông của đồ thị so sánh (Identifiability)

Mô hình Plackett-Luce / Bradley-Terry chỉ xác định được thứ tự toàn cục (đồng nhất tới một hằng số cộng $\mathbf{s} + c\mathbf{1}$) khi siêu đồ thị so sánh $\mathcal{G} = (\mathcal{V}, \{W_b\}_{b=1}^B)$ **liên thông**. Nhờ cơ chế mỏ neo $W_b \cap W_{b+1} \neq \emptyset$ với mọi $b = 1, \dots, B-1$, đồ thị $\mathcal{G}$ được đảm bảo liên thông thành một thành phần duy nhất trên toàn bộ 30 ứng viên chỉ với $B = 6\text{--}8$ cửa sổ.

---

### 3.2. Khử Thiên Kiến Vị Trí & Lân Cận Bằng Hoán Vị Xáo Trộn (Shuffled / Derangement)

#### Vì sao loại bỏ dịch vòng thuần túy (Cyclic Shift)?

Phép dịch vòng $\pi_m(j) = (j + m) \bmod w$ chỉ đổi chỉ số tuyệt đối của từng phần tử, nhưng **bảo toàn toàn bộ cặp lân cận vòng** $(c_j, c_{(j+1)\bmod w})$. Trong ngữ cảnh thị giác đa phương thức (multi-image prompting hoặc image grid), attention của MLLM chịu hai dạng nhiễu:

1. **Thiên kiến vị trí tuyệt đối (Absolute Position Bias):** Ưu tiên ảnh ở slot đầu hoặc slot cuối trong dãy token.
2. **Thiên kiến lân cận / tương phản cục bộ (Adjacency / Visual Bleeding Bias):** Hai ảnh đứng liền kề nhau dễ bị so sánh chéo trực tiếp hoặc bị lẫn đặc trưng patch thị giác ở ranh giới.

Dịch vòng thuần túy chỉ giải quyết được (1) mà giữ nguyên hoàn toàn (2).

#### Thiết kế Hoán vị Derangement phá vỡ lân cận (Adjacency-Breaking Derangement)

Với tập cửa sổ $W_b$ kích thước $w$, tập các hoán vị $\Pi = \{\pi_1, \pi_2, \dots, \pi_{M_{\max}}\}$ được sinh sao cho thỏa mãn tối đa hai điều kiện:

1. **Không điểm bất động (Derangement):** $\pi_m(k) \neq \pi_{m'}(k)$ với mọi vị trí $k$ (đặc biệt giữa $\pi_1$ và $\pi_2$ để 2 lượt tối thiểu bao phủ vị trí hoàn toàn khác nhau).
2. **Phá vỡ cặp liền kề (Adjacency-Breaking):** Hạn chế tối đa việc hai ứng viên $(u, v)$ đứng cạnh nhau lặp lại ở lượt hoán vị tiếp theo.

**Ví dụ minh họa cho $w = 6$ (với $\pi_1 = [1, 2, 3, 4, 5, 6]$):**

- $\pi_2 = [4, 1, 5, 2, 6, 3]$ — *0 điểm bất động, 0 cặp liền kề (kể cả có hướng lẫn vô hướng) trùng với $\pi_1$*.
- $\pi_3 = [2, 6, 3, 1, 4, 5]$ — *tiếp tục đảo cặp lân cận và đẩy các phần tử giữa ra biên*.
- Với $M_{\max} \ge 4$, có thể tiền sinh sẵn bảng **Williams Design** hoặc **Row-Complete Latin Square** cho $w \in \{5, 6\}$ kết hợp một bước ngẫu nhiên hóa chỉ số ban đầu (seeded shuffle) theo từng truy vấn để đảm bảo cân bằng vị trí bậc 1 và bậc 2.

#### Giao diện trích xuất điểm từ MLLM (Scoring Interface)

Pipeline hỗ trợ hai chế độ trích xuất logit từ MLLM cho mỗi cửa sổ $W_b$ ở hoán vị $\pi_m$:

- **Chế độ A (Single-step Candidate-ID Logits — Khuyến nghị cho tốc độ):** Prompt yêu cầu MLLM chọn ứng viên phù hợp nhất trong các nhãn token đơn (ví dụ `A, B, C, D, E, F` tương ứng với $w=6$ slot sau hoán vị). Chỉ cần **1 forward pass (1 output token)** để lấy vector logit thô $\mathbf{z}^{(b,m)} \in \mathbb{R}^w$, ánh xạ ngược về chỉ số ứng viên gốc qua $\pi_m^{-1}$.
- **Chế độ B (Listwise Ranking Generation):** MLLM sinh ra chuỗi xếp hạng đầy đủ (ví dụ `C > A > F > B > E > D`). Khi đó có thể lấy logit từng bước giải mã hoặc dùng trực tiếp thứ tự xếp hạng $\sigma^{(b,m)}$ cho hàm mất mát Plackett-Luce.

---

### 3.3. Hiệu Chỉnh Logit (Logit Calibration / Temperature Scaling)

Các MLLM hiện đại thường được huấn luyện bằng RLHF/DPO nên phân phối logit đầu ra trên các token nhãn (`A..F`) có hiện tượng **overconfidence** (entropy giả tạo rất thấp dù dự đoán sai hoặc dao động mạnh khi đổi thứ tự). Nếu tính entropy trực tiếp trên $\operatorname{softmax}(\mathbf{z}^{(b,m)})$, bộ gating sẽ kích hoạt thoát sớm sai (false early-exit) ngay sau 2 lượt dù cửa sổ vẫn còn bất định.

Do đó, trước mọi phép tính phân phối và gating, logit thô được hiệu chỉnh bằng **Temperature Scaling**:

$$\tilde{z}_i^{(b,m)} = \frac{z_i^{(b,m)}}{\tau}, \qquad p_i^{(b,m)} = \frac{\exp(\tilde{z}_i^{(b,m)})}{\sum_{j \in W_b} \exp(\tilde{z}_j^{(b,m)})}$$

trong đó $\tau > 0$ là hệ số nhiệt độ vô hướng (hoặc hiệu chỉnh thêm bias token nhãn $\mathbf{b}_{\text{label}}$ nếu MLLM có thiên kiến chữ cái như thích chọn token `"A"` hơn `"F"`):

$$\tilde{z}_{\text{slot } k}^{(b,m)} = \frac{z_{\text{slot } k}^{(b,m)} - b_k}{\tau}$$

Tham số $\tau$ (và tùy chọn $b_k$) được học một lần trên tập validation CIR giữ riêng (held-out validation set) bằng cách tối thiểu hóa **Negative Log-Likelihood (NLL)** hoặc **Expected Calibration Error (ECE)** trên bài toán chọn ứng viên đúng trong cửa sổ kích thước $w$.

---

### 3.4. Thoát Sớm (Early-Exit), Entropy/JSD Gating & Retriever Fallback

#### Nguyên tắc $M_{\min} = 2$

Không bao giờ thoát sớm sau lượt $m = 1$. Một MLLM bị position bias nặng có thể đạt entropy cực thấp ở lượt 1 chỉ vì ứng viên đứng ở slot 1 nhận logit vượt trội, trong khi ở lượt 2 (khi slot đó bị xáo trộn đi chỗ khác), phân phối xác suất lại đảo chiều hoàn toàn. Chạy tối thiểu **$M_{\min} = 2$ lượt hoán vị** là điều kiện cần để quan sát được sự nhất quán dưới biến đổi vị trí.

#### Công thức đo lường độ bất định & bất đồng tại bước $m \ge 2$

Gọi $\bar{p}^{(b,m)}$ là phân phối xác suất trung bình tích lũy qua $m$ lượt hoán vị đã khử ánh xạ về ID ứng viên gốc:

$$\bar{p}^{(b,m)} = \frac{1}{m} \sum_{t=1}^{m} p^{(b,t)} \in \Delta^{w-1}$$

Ta sử dụng hai chỉ số chuẩn hóa trong đoạn $[0, 1]$ để độc lập với kích thước cửa sổ $w$ và số lượt $m$:

1. **Entropy chuẩn hóa của phân phối trung bình ($\hat{H}$):** Đo độ phân tán/mơ hồ tổng thể sau khi đã trung bình hóa qua các hoán vị:
   $$\hat{H}\!\left(\bar{p}^{(b,m)}\right) = -\frac{1}{\log w} \sum_{i \in W_b} \bar{p}_i^{(b,m)} \log \bar{p}_i^{(b,m)} \in [0, 1]$$

2. **Jensen-Shannon Divergence chuẩn hóa ($\widehat{\text{JSD}}$):** Đo mức độ bất đồng giữa các lượt hoán vị (thành phần bất định do position/neighbor bias):
   $$\widehat{\text{JSD}}^{(b,m)} = \frac{1}{\log m} \left( H\!\left(\bar{p}^{(b,m)}\right) - \frac{1}{m} \sum_{t=1}^{m} H\!\left(p^{(b,t)}\right) \right) \in [0, 1]$$
   *(Lưu ý: Khi $m = 2$, $\widehat{\text{JSD}}^{(b,2)}$ trùng khớp với JSD nhị phân chuẩn cơ số 2. Với mọi $m \ge 2$, đồng nhất thức phân tách bất định $H(\bar{p}) = \frac{1}{m}\sum_{t=1}^m H(p^{(t)}) + \text{JSD}$ đảm bảo $0 \le \widehat{\text{JSD}}^{(b,m)} \le 1$.)*

#### Ma trận quyết định Gating (4 trạng thái ngữ nghĩa)

| Điều kiện quan sát ($m \ge 2$) | Ý nghĩa thông tin | Hành động của Pipeline |
| :--- | :--- | :--- |
| $\hat{H}(\bar{p}^{(b,m)}) \le \tau_{\text{ent}}$ **VÀ** $\widehat{\text{JSD}}^{(b,m)} \le \tau_{\text{jsd}}$ | MLLM vừa chắc chắn về người thắng, vừa nhất quán qua các hoán vị. | **Early-Exit:** Dừng cửa sổ $b$ tại bước $m$, gán $\gamma_b = 1.0$. |
| $\widehat{\text{JSD}}^{(b,m)} > \tau_{\text{jsd}}$ và $m < M_{\max}$ | Bất đồng giữa các hoán vị còn cao (nhiễu vị trí chưa triệt tiêu hết). | **Chạy tiếp:** Thực hiện hoán vị $\pi_{m+1}$. |
| $\hat{H}(\bar{p}^{(b,m)}) > \tau_{\text{ent}}$, $\widehat{\text{JSD}} \le \tau_{\text{jsd}}$ và $m < M_{\max}$ | MLLM nhất quán nhưng các ảnh quá giống nhau (aleatoric ambiguity). | **Chạy tiếp** (hoặc dừng sớm có điều kiện nếu muốn tiết kiệm hơn khi $\widehat{\text{JSD}}$ cực thấp qua 3 lượt). |
| Đạt $m = M_{\max}$ mà vẫn không thỏa ngưỡng | Độ bất định cao kéo dài trên cửa sổ $b$. | **Kích hoạt chế độ Fallback:** Giảm độ tin cậy của cửa sổ $b$ xuống $\gamma_b < 1$, tăng trọng số cho retriever gốc ở bước trộn cuối. |

#### Cơ chế Fallback trộn điểm với Retriever gốc

Khi một hoặc nhiều cửa sổ rơi vào trạng thái entropy cao kéo dài tại $M_{\max}$, độ tin cậy cục bộ được suy giảm theo công thức trơn:

$$\gamma_b = \max\!\left(\gamma_{\min},\; 1 - \alpha_{\gamma} \cdot \max\!\left(0,\; \hat{H}(\bar{p}^{(b)}) - \tau_{\text{ent}}\right)\right)$$

Đồng thời, sau khi giải được vector điểm ẩn toàn cục $\mathbf{s}^{\text{PL}}$ từ MLE, ta tính chỉ số bất định toàn truy vấn $u_q \in [0, 1]$ (ví dụ trung bình có trọng số của $\hat{H}(\bar{p}^{(b)})$ hoặc tỷ lệ cửa sổ chạm $M_{\max}$). Điểm xếp hạng cuối cùng được trộn tuyến tính sau khi chuẩn hóa z-score (hoặc temperature scaling riêng trên tập validation) để đồng bộ thang đo:

$$s_i^{\text{final}} = (1 - \beta_q)\,\tilde{s}_i^{\text{PL}} + \beta_q\,\tilde{r}_i, \qquad \beta_q = \beta_0 + (\beta_{\max} - \beta_0) \cdot \operatorname{clip}\!\left(\frac{u_q - u_{\text{low}}}{u_{\text{high}} - u_{\text{low}}},\; 0,\; 1\right)$$

Nhờ đó, với các truy vấn dễ (MLLM tự tin, $\beta_q \approx \beta_0 \approx 0$), thứ hạng do MLLM quyết định hoàn toàn; với các truy vấn mơ hồ kéo dài (MLLM dao động), pipeline tự động tựa về tiên nghiệm an toàn của retriever gốc thay vì để nhiễu ngẫu nhiên đảo lộn top-1.

---

### 3.5. Ước Lượng Điểm Ẩn Toàn Cục Qua Plackett-Luce / Bradley-Terry

Sau khi hoàn thành cả $B$ cửa sổ, mục tiêu là ước lượng vector điểm ẩn toàn cục $\mathbf{s} = (s_1, s_2, \dots, s_{30}) \in \mathbb{R}^{30}$ sao cho nhất quán tối đa với toàn bộ quan sát cục bộ. Dưới đây là 3 biến thể công thức MAP (Maximum A Posteriori) với điều chuẩn $L_2$ ($\lambda > 0$):

#### Biến thể 1: Soft Luce / Distributional Plackett-Luce MAP (Phù hợp nhất cho Chế độ A — Logit phân phối)

Mỗi cửa sổ $W_b$ cung cấp một phân phối xác suất đã hiệu chỉnh và khử thiên kiến $\bar{p}^{(b)} \in \Delta^{w-1}$ cùng trọng số tin cậy $\gamma_b \in [\gamma_{\min}, 1]$. Hàm mục tiêu tối thiểu hóa là Cross-Entropy có trọng số giữa phân phối quan sát $\bar{p}^{(b)}$ và phân phối mô hình $q^{(b)}(\mathbf{s})$:

$$q_i^{(b)}(\mathbf{s}) = \frac{\exp(s_i)}{\sum_{j \in W_b} \exp(s_j)}, \quad i \in W_b$$

$$\mathcal{L}_{\text{Luce}}(\mathbf{s}) = -\sum_{b=1}^{B} \gamma_b \sum_{i \in W_b} \bar{p}_i^{(b)} \log q_i^{(b)}(\mathbf{s}) + \frac{\lambda}{2} \|\mathbf{s}\|_2^2$$

- **Gradient giải tích:**
  $$\frac{\partial \mathcal{L}_{\text{Luce}}}{\partial s_i} = \sum_{b:\, i \in W_b} \gamma_b \left(q_i^{(b)}(\mathbf{s}) - \bar{p}_i^{(b)}\right) + \lambda s_i$$
- **Tính chất tối ưu:** Vì $-\log q_i^{(b)}(\mathbf{s}) = -s_i + \log \sum_{j \in W_b} \exp(s_j)$ là hàm lồi theo $\mathbf{s}$ (log-sum-exp) và $\frac{\lambda}{2}\|\mathbf{s}\|_2^2$ lồi ngặt với $\lambda > 0$, bài toán có **nghiệm duy nhất toàn cục**. Hơn nữa, tại điểm tối ưu $\nabla \mathcal{L}_{\text{Luce}}(\mathbf{s}^*) = \mathbf{0}$, cộng tất cả các thành phần gradient lại ta thu được tự động $\lambda \sum_{i=1}^{K} s_i^* = 0 \implies \sum_{i=1}^{K} s_i^* = 0$ (không cần ràng buộc đặt gốc $\mathbf{s}$ thủ công).

#### Biến thể 2: Full / Top-$k$ Plackett-Luce MAP (Phù hợp cho Chế độ B — Sinh thứ hạng đầy đủ)

Nếu MLLM sinh ra thứ hạng đầy đủ $\sigma^{(b,m)} = (\sigma_1, \sigma_2, \dots, \sigma_w)$ ở mỗi lượt hoán vị, xác suất Plackett-Luce chuẩn của thứ hạng đó là tích xác suất chọn tuần tự không hoàn lại:

$$\mathcal{L}_{\text{PL}}(\mathbf{s}) = -\sum_{b=1}^{B} \frac{\gamma_b}{m_b} \sum_{t=1}^{m_b} \sum_{r=1}^{w-1} \log \frac{\exp(s_{\sigma_r^{(b,t)}})}{\sum_{u=r}^{w} \exp(s_{\sigma_u^{(b,t)}})} + \frac{\lambda}{2} \|\mathbf{s}\|_2^2$$

#### Biến thể 3: Soft Bradley-Terry Pairwise MAP (Tăng cường phân giải thứ bậc ngoài Top-1)

Với Chế độ A (chỉ lấy logit chọn phần tử tốt nhất), phân phối $\bar{p}^{(b)}$ đôi khi dồn khối lượng lớn vào top-1 của cửa sổ khiến các hạng 2, 3, 4 có độ phân biệt kém. Ta có thể chuyển đổi logit trung bình đã hiệu chỉnh $\bar{z}_i^{(b)} = \frac{1}{m_b}\sum_{t=1}^{m_b} \tilde{z}_i^{(b,t)}$ thành xác suất thắng từng cặp $w_{ij}^{(b)} = \sigma(\bar{z}_i^{(b)} - \bar{z}_j^{(b)}) = \frac{\bar{p}_i^{(b,\text{geo})}}{\bar{p}_i^{(b,\text{geo})} + \bar{p}_j^{(b,\text{geo})}}$ (hoặc $\frac{\bar{p}_i^{(b)}}{\bar{p}_i^{(b)} + \bar{p}_j^{(b)}}$) và tối ưu:

$$\mathcal{L}_{\text{BT}}(\mathbf{s}) = -\sum_{b=1}^{B} \gamma_b \sum_{\substack{i, j \in W_b \\ i \neq j}} w_{ij}^{(b)} \log \sigma(s_i - s_j) + \frac{\lambda}{2} \|\mathbf{s}\|_2^2$$

**Tốc độ giải:** Với $K = 30$, tối ưu $\mathcal{L}_{\text{Luce}}$, $\mathcal{L}_{\text{PL}}$, hay $\mathcal{L}_{\text{BT}}$ bằng **L-BFGS**, **Newton-Raphson**, hoặc thuật toán **MM (Minorization-Maximization)** của Hunter hội tụ sau $\sim 10\text{--}25$ bước lặp, tốn **dưới $1\text{ ms}$ trên CPU**.

---

## 4. Mã Giả Triển Khai End-to-End (Algorithm Pseudocode)

```python
import math
import numpy as np
from scipy.optimize import minimize

def normalized_entropy(p: np.ndarray, eps: float = 1e-12) -> float:
    p_safe = np.clip(p, eps, 1.0)
    h = -np.sum(p_safe * np.log(p_safe))
    return float(h / math.log(len(p)))

def normalized_jsd(probs_list: list[np.ndarray], eps: float = 1e-12) -> float:
    m = len(probs_list)
    if m < 2:
        return 1.0
    p_bar = np.mean(probs_list, axis=0)
    def _raw_entropy(p):
        ps = np.clip(p, eps, 1.0)
        return float(-np.sum(ps * np.log(ps)))
    jsd = _raw_entropy(p_bar) - np.mean([_raw_entropy(p) for p in probs_list])
    return float(max(0.0, jsd) / math.log(m))

def fit_global_soft_luce(
    K: int,
    window_obs: list[tuple[list[int], np.ndarray, float]],
    l2_reg: float = 1e-2,
) -> np.ndarray:
    """
    window_obs: list of (candidate_indices, p_bar_window, gamma_b)
    Giải bài toán lồi Soft Luce MAP để trả về vector điểm ẩn s in R^K.
    """
    def objective_and_grad(s: np.ndarray):
        loss = 0.5 * l2_reg * float(np.dot(s, s))
        grad = l2_reg * s.copy()
        for idxs, p_bar, gamma in window_obs:
            s_win = s[idxs]
            s_shift = s_win - np.max(s_win)
            exp_s = np.exp(s_shift)
            q_win = exp_s / np.sum(exp_s)
            log_q = s_shift - np.log(np.sum(exp_s))
            loss -= gamma * float(np.dot(p_bar, log_q))
            grad[idxs] += gamma * (q_win - p_bar)
        return loss, grad

    res = minimize(
        objective_and_grad,
        x0=np.zeros(K, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
    )
    return res.x

def rerank_cir_top_k(
    query,
    candidates: list,          # độ dài K = 30, sắp xếp theo retriever gốc
    retriever_scores: np.ndarray,
    mllm_score_fn,             # (query, ordered_imgs) -> raw logits np.ndarray shape (w,)
    permutations_table: dict,  # ánh xạ w -> list M_max hoán vị derangement (0-indexed)
    w: int = 6,
    a: int = 1,
    m_min: int = 2,
    m_max: int = 5,
    tau_cal: float = 1.5,
    tau_ent: float = 0.55,
    tau_jsd: float = 0.10,
    gamma_min: float = 0.35,
    alpha_gamma: float = 1.5,
    l2_reg: float = 1e-2,
    beta_0: float = 0.05,
    beta_max: float = 0.50,
    u_low: float = 0.55,
    u_high: float = 0.85,
) -> list[int]:
    K = len(candidates)
    remaining = list(range(K))
    anchors: list[int] = []
    window_obs = []
    high_uncert_flags = []
    window_entropies = []

    while remaining:
        # 1. Tạo cửa sổ hiện tại: anchors + ứng viên mới
        need_new = min(w - len(anchors), len(remaining))
        win_idxs = anchors + remaining[:need_new]
        remaining = remaining[need_new:]

        # Nếu cửa sổ cuối thiếu phần tử (ví dụ K=30, w=6, a=1 -> cửa sổ cuối 5 ảnh),
        # giữ nguyên kích thước hoặc pad thêm anchor phụ nếu prompt yêu cầu w cố định.
        cur_w = len(win_idxs)
        perms = permutations_table[cur_w]

        probs_history = []
        early_exited = False

        # 2. Chạy vòng lặp hoán vị + Calibration + Early-Exit Gate
        for m in range(1, min(m_max, len(perms)) + 1):
            perm = perms[m - 1]  # Anchor cũng bị xáo trộn theo perm!
            ordered_win_idxs = [win_idxs[slot] for slot in perm]
            ordered_imgs = [candidates[idx] for idx in ordered_win_idxs]

            raw_logits = mllm_score_fn(query, ordered_imgs)
            cal_logits = raw_logits / tau_cal
            cal_logits -= np.max(cal_logits)
            p_perm = np.exp(cal_logits)
            p_perm /= np.sum(p_perm)

            # Ánh xạ ngược xác suất về thứ tự win_idxs chuẩn
            p_canonical = np.zeros(cur_w, dtype=np.float64)
            for slot_pos, orig_pos in enumerate(perm):
                p_canonical[orig_pos] = p_perm[slot_pos]
            probs_history.append(p_canonical)

            if m >= m_min:
                p_bar = np.mean(probs_history, axis=0)
                h_norm = normalized_entropy(p_bar)
                jsd_norm = normalized_jsd(probs_history)
                if h_norm <= tau_ent and jsd_norm <= tau_jsd:
                    early_exited = True
                    break

        p_bar = np.mean(probs_history, axis=0)
        h_final = normalized_entropy(p_bar)
        window_entropies.append(h_final)

        if early_exited:
            gamma_b = 1.0
            high_uncert_flags.append(False)
        else:
            gamma_b = max(gamma_min, 1.0 - alpha_gamma * max(0.0, h_final - tau_ent))
            high_uncert_flags.append(True)

        window_obs.append((win_idxs, p_bar, gamma_b))

        # 3. Chọn a anchor mạnh nhất từ phân phối đã khử thiên kiến p_bar
        top_local = np.argsort(-p_bar)[:a]
        anchors = [win_idxs[pos] for pos in top_local]

    # 4. Ước lượng điểm ẩn toàn cục qua Soft Luce / Plackett-Luce MAP
    s_pl = fit_global_soft_luce(K, window_obs, l2_reg=l2_reg)

    # 5. Uncertainty-Aware Retriever Fallback Fusion
    def _zscore(x: np.ndarray) -> np.ndarray:
        std = np.std(x)
        return (x - np.mean(x)) / (std + 1e-8)

    u_q = float(np.mean(window_entropies))
    ratio = np.clip((u_q - u_low) / (u_high - u_low + 1e-8), 0.0, 1.0)
    beta_q = beta_0 + (beta_max - beta_0) * float(ratio)

    s_final = (1.0 - beta_q) * _zscore(s_pl) + beta_q * _zscore(retriever_scores)
    return list(np.argsort(-s_final))
```

---

## 5. Phân Tích Chi Phí Tính Toán & Độ Trễ

Xét cấu hình tiêu chuẩn $K = 30$, $w = 6$, $a = 1$ ($B = 6$ cửa sổ) với $M_{\min} = 2$ và $M_{\max} = 5$:

| Phương pháp | Số lượt gọi MLLM / truy vấn | Số ảnh tối đa / lượt | Chi phí giải tổng hợp | Ghi chú độ trễ & chất lượng |
| :--- | :---: | :---: | :---: | :--- |
| **Pairwise Bradley-Terry đầy đủ** ($\binom{30}{2}$) | $435$ lượt ($870$ nếu 2 hoán vị) | $2$ ảnh | $< 1\text{ ms}$ | Độ chính xác lý thuyết cao nhất nhưng bất khả thi cho inference thực tế. |
| **Sliding Window cố định không Gating** ($M = 5$) | $6 \times 5 = 30$ lượt | $6$ ảnh | $< 1\text{ ms}$ | Khử thiên kiến tốt, nhưng lãng phí compute cho các cửa sổ dễ. |
| **Pipeline đề xuất (Early-Exit $M_{\min}=2, M_{\max}=5$)** | **Min:** $12$ lượt<br>**Kỳ vọng:** $\sim 14\text{--}18$ lượt<br>**Max:** $30$ lượt | $6$ ảnh | $< 1\text{ ms}$ | **Tiết kiệm 40–60% số lần gọi MLLM** so với chạy cố định $M_{\max}=5$; các cửa sổ ở cùng tầng hoặc các batch truy vấn có thể chạy song song cho lượt $1, 2$. |

*Lưu ý tối ưu hóa suy luận (KV-Cache / Batching):* Tại bước $m = 1$ và $m = 2$ của một cửa sổ, vì $M_{\min} = 2$ là bắt buộc, **hai lượt hoán vị đầu tiên có thể được gửi song song trong cùng một batch** thay vì chạy tuần tự. Chỉ từ lượt $m = 3$ trở đi mới cần kiểm tra điều kiện gating tuần tự. Điều này cắt giảm một nửa số vòng lặp tuần tự tối thiểu trên mỗi cửa sổ.

---

## 6. Các Rủi Ro Tiềm Ẩn, Trường Hợp Biên & Giải Pháp

1. **Thống trị tuyệt đối của Anchor (Quasi-complete Separation trong MLE):**
   - *Rủi ro:* Nếu ứng viên mỏ neo thắng với xác suất $\bar{p}_{\text{anchor}} \approx 1.0$ ở mọi cửa sổ, nghiệm MLE thuần ($\lambda = 0$) sẽ phân kỳ $s_{\text{anchor}} \to +\infty$, đồng thời các ứng viên không phải anchor trong hai cửa sổ khác nhau sẽ mất khả năng so sánh chính xác.
   - *Giải pháp:* Luôn giữ điều chuẩn $L_2$ ($\lambda \in [10^{-3}, 10^{-1}]$) kết hợp Temperature Scaling $\tau > 1$ để tránh phân phối suy biến về one-hot; nếu vẫn xảy ra áp đảo mạnh, tăng số mỏ neo lên $a = 2$ hoặc dùng **Biến thể 3 (Soft Bradley-Terry)** trên toàn bộ cặp trong cửa sổ.
2. **Chọn sai Mỏ Neo do nhiễu ở lượt đầu:**
   - *Rủi ro:* Nếu chọn anchor trước khi hoàn tất vòng lặp hoán vị, position bias có thể đưa nhầm một ảnh kém làm cầu nối sang cửa sổ sau.
   - *Giải pháp:* Chỉ chốt anchor sau khi cửa sổ $b$ đã chạy xong ít nhất $M_{\min}=2$ lượt và lấy $\arg\max \bar{p}^{(b)}$.
3. **Lệch thang đo khi Fallback trộn điểm với Retriever gốc:**
   - *Rủi ro:* Điểm cosine similarity của CLIP/BLIP thường tập trung trong khoảng hẹp $[0.20, 0.35]$, trong khi điểm ẩn Plackett-Luce trải dài $[-3, +3]$. Cộng trực tiếp sẽ làm retriever bị vô hiệu hóa hoặc áp đảo hoàn toàn.
   - *Giải pháp:* Chuẩn hóa z-score theo từng truy vấn (như trong mã giả) hoặc học hệ số scaling $(a_r, b_r)$ cho retriever và $a_{\text{PL}}$ cho $\mathbf{s}^{\text{PL}}$ trên tập validation.
4. **Cửa sổ đuôi không chia hết ($|W_B| < w$):**
   - *Rủi ro:* Với $K=30, w=6, a=1$, cửa sổ thứ 6 chỉ có $5$ ảnh ($1$ anchor + $4$ ảnh mới). Thay đổi kích thước cửa sổ có thể làm thay đổi phân phối entropy $\hat{H}$ hoặc làm lệch bias prompt của MLLM.
   - *Giải pháp:* Dùng $\hat{H}$ chuẩn hóa theo $\log |W_B|$ **hoặc** bổ sung thêm 1 mỏ neo phụ (ứng viên hạng 2 của cửa sổ 5) vào cửa sổ 6 để giữ cố định $w = 6$ cho tất cả các lần gọi MLLM.
5. **Tập ứng viên chứa nhiều ảnh gần trùng lặp (Near-duplicates / CIRR Subsets):**
   - *Rủi ro:* Trên các subset có tính phân biệt cực mịn (fine-grained subsets), 5–6 ảnh ứng viên đều rất giống nhau khiến entropy $\hat{H}(\bar{p})$ luôn cao, dễ chạm $M_{\max}$ liên tục và gây chậm pipeline.
   - *Giải pháp:* Theo dõi riêng $\widehat{\text{JSD}}$: nếu $\widehat{\text{JSD}} \le \tau_{\text{jsd}}^{\text{tight}}$ ổn định qua $m = 2, 3$ nhưng $\hat{H}$ vẫn cao, đó là **bất định nội tại (aleatoric)** của ảnh chứ không phải position bias — chạy thêm hoán vị cũng không giảm được entropy. Có thể thêm nhánh thoát sớm thứ cấp cho trạng thái này và kích hoạt thẳng Retriever Fallback.

---

## 7. Kế Hoạch Thực Nghiệm & Ablation Study Trên CIR Benchmarks

### 7.1. Tập dữ liệu & Chỉ số đánh giá chuẩn

- **CIRR:** Đánh giá toàn cục với `Recall@1, 5, 10, 50` và đặc biệt là `Recall_subset@1, 2, 3` (kiểm tra năng lực phân biệt tinh tế giữa các ảnh gần giống nhau trong cùng subset — điểm mạnh của MLLM reranker).
- **FashionIQ** (Dress, Shirt, Toptee): Đánh giá bằng `Recall@10` và `Recall@50` (và `R@1, R@5` trong phân tích nội bộ trên top-30).
- **CIRCO:** Đánh giá đa nhãn đích (multiple ground-truths) bằng `mAP@5, 10, 25, 50`.
- **Chỉ số hiệu năng & độ ổn định:**
  - *Trung bình số lượt gọi MLLM / truy vấn* ($\overline{\text{Calls}}$).
  - *Position Flip Rate (PFR):* Tỷ lệ cặp/top-1 bị đảo thứ hạng khi đảo thứ tự input ban đầu của 30 ứng viên.
  - *ECE (Expected Calibration Error)* của $\bar{p}^{(b)}$ trước và sau Temperature Scaling.

### 7.2. Ma trận thí nghiệm Ablation đề xuất

| ID | Cấu hình biến thể | Mục tiêu kiểm chứng |
| :--- | :--- | :--- |
| **A0** | First-Stage Retriever (Baseline, không rerank) | Thiết lập đường cơ sở (Upper bound của reranker bị chặn bởi `Recall@30` của A0). |
| **A1** | Sliding Window không anchor (hoặc giữ nguyên thứ tự gốc không shuffle anchor) | Đo đóng góp của việc **có mỏ neo** và **xáo trộn mỏ neo** vào chất lượng nối điểm. |
| **A2** | Anchored Sliding Window + **Cyclic Shift** ($M$ cố định) | Đối chứng trực tiếp với **Shuffled/Derangement** qua chỉ số PFR và `Recall@1`. |
| **A3** | Anchored + Derangement + **Logit thô** (không Temperature Scaling) | Kiểm chứng hiện tượng false early-exit và độ chính xác của ECE khi bỏ calibration. |
| **A4** | Ablation Gating: cố định $M=1$, $M=2$, $M=5$, chỉ dùng $\hat{H}$, chỉ dùng $\text{JSD}$, và **Joint $\hat{H} + \text{JSD}$** | Vẽ đường cong Pareto giữa **Accuracy (`R@1`, `mAP@5`) vs. Compute ($\overline{\text{Calls}}$)**. |
| **A5** | Tổng hợp điểm: Trung bình cục bộ / Tournament vs. **Soft-Luce MLE** vs. **Plackett-Luce** vs. **Soft-BT MLE** | So sánh khả năng khôi phục thứ hạng toàn cục, đặc biệt ở vùng rank $2\text{--}10$. |
| **A6** | Tắt vs. Bật **Uncertainty-Aware Retriever Fallback** | Đo mức giảm thiểu sụt giảm hiệu năng trên các truy vấn khó (worst-case / tail robustness). |

### 7.3. Dải siêu tham số khởi điểm khuyến nghị (Hyperparameter Grid)

- **Cửa sổ & Mỏ neo:** $w \in \{5, 6\}$, $a \in \{1, 2\}$.
- **Ngân sách hoán vị:** $M_{\min} = 2$, $M_{\max} \in \{4, 5, 6\}$.
- **Calibration:** $\tau_{\text{cal}}$ học trực tiếp trên validation NLL (kỳ vọng nằm trong $[1.2, 2.5]$ với các MLLM hiện đại).
- **Ngưỡng Gating:** $\tau_{\text{ent}} \in \{0.45, 0.55, 0.65\}$, $\tau_{\text{jsd}} \in \{0.05, 0.10, 0.15\}$.
- **Regularization & Fallback:** $\lambda \in \{10^{-3}, 10^{-2}, 10^{-1}\}$, $\beta_0 \in \{0.0, 0.05\}$, $\beta_{\max} \in \{0.40, 0.60\}$.

---

## 8. Các Bước Tiếp Theo Đề Xuất (Next Steps)

1. **Kiểm chứng toán học bằng mô phỏng tổng hợp (Synthetic Simulation):** Viết script giả lập 30 điểm ẩn thực, tiêm nhiễu position/adjacency bias và overconfidence để kiểm tra độ chính xác khôi phục thứ hạng (Kendall's $\tau$, Recall@1) giữa Soft-Luce và Soft-BT trước khi chạy trên MLLM thật.
2. **Chốt giao diện MLLM Scorer & Prompt:** Xác định dùng **Single-step Candidate-ID Logits** (tốc độ cao, tương thích trực tiếp Soft-Luce/Soft-BT) hay **Listwise Generation** (Plackett-Luce) tùy theo API/backbone (ví dụ Qwen2.5-VL, InternVL, Gemini).
3. **Triển khai module Python hoàn chỉnh & chạy Calibration:** Viết module reranker có thể cắm trực tiếp sau bất kỳ CIR retriever nào (CLIP4Cir, MagicLens, SEARLE, BLIP2-CIR) và fit $\tau_{\text{cal}}$ trên tập validation của CIRR/CIRCO.
