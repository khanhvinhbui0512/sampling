# Báo cáo thực nghiệm GSM8K và tiến độ Future Plan

**Cập nhật 01/12/2026 (ICT).** Cả năm phương pháp đã hoàn tất
**300 câu GSM8K × 8 seed chung (0–7)**. VGB và VGB-Momentum cùng đạt
**96,33% Pass@8**. [Bảng kết quả cuối](#kết-quả-trên-tám-seed-chung).
Đối chứng verifier và cả năm sampler trên checkpoint VRPO của bước 2
đều đã hoàn tất tám seed. [Kết quả bước 2](#trạng-thái-future-plan-bước-2).

## 1. Thiết lập

- Mô hình `GSAI-ML/LLaDA-8B-Instruct`, Hugging Face revision
  `08b83a6feb34df1a6011b80c3c00c7563e963b07`.
- Dữ liệu là cùng 300 câu GSM8K test, seed 0–7 cho mỗi phương pháp,
  tổng cộng 2.400 bản sinh/phương pháp. Các bảng ít seed hơn ghi lại những
  mốc đã có trước đó.
- Độ dài sinh 256 token, block 32, nhiệt độ token 0,8. Base dùng low-confidence
  với 256 bước; TLC dùng nhiệt độ vị trí 1. Hai phương pháp này chạy mã tác giả
  ở commit `23e6d8831c7e81fa98365ebfc4fe123a43280230`.
- ReMDM-Loop chạy bản chuyển thể cục bộ trên cùng câu hỏi/seed. NFE mỗi bản sinh
  là 512, so với 256 của Base và TLC. Vì vậy so sánh ReMDM về chất lượng **chưa
  cân bằng chi phí mô hình**.
- Đáp án được lấy theo parser GSM8K của mã tác giả: `\\boxed{...}` hoặc
  `<answer>...</answer>`. pass@1 là tỷ lệ đúng trên tất cả bản sinh; pass@4 là
  xác suất ít nhất một mẫu đúng khi lấy bốn mẫu trong số mẫu sinh cho mỗi
  câu. Khoảng tin cậy 95% bootstrap trên 300 câu, 10.000 lần lấy mẫu lại.

Thiết lập 300 câu, độ dài 256, block 32 và nhiệt độ 0,8/1 khớp mô tả của
[paper Two-Temperatures](https://arxiv.org/html/2604.09921); mã Base/TLC lấy
từ [repository tác giả ở commit đã ghim](https://github.com/metodj/2-temps-dLLM/tree/23e6d8831c7e81fa98365ebfc4fe123a43280230).

## 2. Kết quả trên 5 seed chung

| Phương pháp | Đúng / 1.500 | pass@1 | pass@4 | pass@5 | NFE/bản sinh | Lượt gọi verifier/bản sinh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1.187 | 79,13% | 91,60% | 92,67% | 256 | 0 |
| TLC | 1.090 | 72,67% | 92,13% | 93,67% | 256 | 0 |
| ReMDM-Loop | 1.202 | **80,13%** | 92,73% | 94,00% | 512 | 0 |
| VGB | 1.094 | 72,93% | 92,73% | **94,33%** | 256 | 344,54 |
| VGB-Momentum | 1.183 | 78,87% | **93,27%** | **94,33%** | 256 | 287,13 |

VGB thấp hơn Base **6,20 điểm phần trăm pass@1** (95% CI −8,60 đến −3,67).
Ở pass@4, VGB ngang ReMDM-Loop và hơn Base **1,13 điểm** (−1,00 đến +3,33).
Ở pass@5, VGB giải được **283/300 câu** so với **278/300** của Base,
chênh **+1,67 điểm** (−0,67 đến +4,00). Cả hai khoảng tin cậy cho mức tăng
đều chứa 0. Pass@4 lấy bốn mẫu trong năm mẫu của mỗi câu. Pass@5 đo tỷ lệ
câu có ít nhất một đáp án đúng trong cả năm mẫu.

So với VGB, Momentum tăng **5,93 điểm pass@1** (95% CI +3,67 đến +8,20)
và **0,53 điểm pass@4** (−1,73 đến +2,73). Hai phương pháp cùng đạt 283/300
câu ở pass@5. Momentum dùng 256 NFE và giảm số lượt gọi verifier khoảng 17%.

Thời gian trung bình ghi trong các tệp sinh là 9,00 giây/bản sinh với Base,
9,00 với TLC, 17,25 với ReMDM-Loop, 9,24 với VGB và 9,24 với VGB-Momentum.
Số lời giải đúng khác nhau trung bình mỗi câu lần lượt là 3,84, 3,63, 3,85,
3,64 và 3,94. Phép đếm này chuẩn hóa chữ hoa và khoảng trắng, bỏ phần đáp án,
rồi đếm các đoạn lời giải khác nhau về văn bản.

Đã kiểm tra 25 tệp sinh trên cùng thứ tự câu hỏi, prompt và đáp án chấm điểm.
[Số liệu, chi phí và khoảng tin cậy của 5 seed](combined-seeds-00-04-with-momentum.json).

### VGB-Momentum

Lượt `fc-01M8N477CW91GM0PQ4CD740PDR` đã hoàn tất 300 câu × seed 0–4 trên
`lmc-attention`. Lượt này dùng lại checkpoint verifier của VGB, cùng batch 8
và 256 NFE/bản sinh. Mỗi block dành 8 lượt gọi mô hình cho tìm kiếm và 24 lượt
cho phần hoàn tất token. Biến thể Momentum dùng hệ số `chi=1.0` theo cấu hình
mặc định trong mã. Modal Volume lưu từng seed khi hoàn tất.
[Thông tin job và ngân sách](vgb-momentum-lmc-attention-capped-seed-00.json).

Bảng dưới ghép **300 câu và bốn seed 0–3** của cả năm phương pháp.

| Phương pháp | Đúng / 1.200 | Pass@1 | Pass@4 | NFE/bản sinh | Lượt gọi verifier/bản sinh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 951 | 79,25% | 91,33% | 256 | 0 |
| TLC | 877 | 73,08% | 93,00% | 256 | 0 |
| ReMDM-Loop | 959 | **79,92%** | 93,00% | 512 | 0 |
| VGB | 885 | 73,75% | 93,00% | 256 | 344,30 |
| VGB-Momentum | 952 | 79,33% | **94,00%** | 256 | 287,13 |

So với VGB thường, Momentum tăng 5,58 điểm phần trăm pass@1 (bootstrap
ghép cặp 95% CI +3,08 đến +8,00). Pass@4 tăng 1,00 điểm, với khoảng tin cậy
từ −1,67 đến +4,00 điểm. Mức tăng pass@4 còn chưa chắc chắn. Trên cả 1.200
bản sinh Momentum, đã xác nhận 64 NFE tìm kiếm và 192 NFE hoàn tất mỗi bản
sinh, cùng mã băm checkpoint verifier.
[Kết quả và khoảng tin cậy trên bốn seed chung](combined-seeds-00-03-with-momentum.json).

### Mở rộng lên Pass@8

Giữ nguyên 300 câu, prompt, mô hình, cấu hình sampler và checkpoint verifier.
Pass@8 đo tỷ lệ câu có ít nhất một lời giải đúng trong tám seed 0–7.

| Phương pháp | Seed dùng lại | Seed cần sinh thêm | Workspace lượt mới |
| --- | --- | --- | --- |
| Base | 0–6 | 7 | `khanhvinhbui0512` |
| TLC | 0–5 | 6–7 | `khanhvinhbui0512` |
| ReMDM-Loop | 0–5 | 6–7 | `khanhvinhbui0512` |
| VGB | 0–4 | 5–7 | `optimization` |
| VGB-Momentum | 0–4 | 5–7 | `lmc-transformer` |

Base seed 6 lấy từ lượt lưu trên `rlwithnam`. Lượt lưu dùng batch 8 và
cùng revision LLaDA. Base seed 5 ở lượt lưu và lượt `numerical` trùng từng
token trên đủ 300 câu. Seed 6 đã đối chiếu lại prompt, đáp án chấm điểm,
độ dài 256 token và 256 NFE mỗi bản sinh. Năm phương pháp cần tổng cộng 3.300
bản sinh mới ngoài các lượt đã gửi trước đó.

| Job đã gửi | Workspace | Call ID | Dự trù tổng GPU của workspace, gồm dự phòng |
| --- | --- | --- | ---: |
| VGB seed 5–7 | `optimization` | `fc-01M8NH1M3D13D1N8W0455990FY` | 29,29 USD |
| VGB-Momentum seed 5–7 | `lmc-transformer` | `fc-01M8NH89KV2ZJKF1R43VEPPBSW` | 24,24 USD |
| Base, TLC, ReMDM-Loop seed 6–7 | `khanhvinhbui0512` | `fc-01M8NHAAFN75CN7VP9PWEB8K1Z` | 24,24 USD |

Ba lượt bổ sung dùng một GPU mỗi workspace và lưu dữ liệu theo seed. Job
baseline dùng lại Base seed 6 đã lưu trong volume đích. Xem manifest cho
[VGB](vgb-optimization-capped-seed-05.json),
[VGB-Momentum](vgb-momentum-lmc-transformer-capped-seed-05.json) và
[baseline](capped-khanhvinhbui0512-seeds-06-07-dispatch.json).

**Trạng thái khi chốt kết quả**

| Workspace | Tiến độ | GPU đã tính trong kỳ |
| --- | --- | ---: |
| `optimization` | VGB seed 5–7 đã hoàn tất và lưu đủ kết quả | 12,14 USD |
| `lmc-transformer` | VGB-Momentum seed 5–7 đã hoàn tất và lưu đủ kết quả | 7,82 USD |
| `khanhvinhbui0512` | Base, TLC và ReMDM-Loop đã đủ tám seed | 15,65 USD |

#### Kết quả trên tám seed chung

| Phương pháp | Pass@1 | Pass@4 | Pass@8 | Câu có đáp án đúng trong 8 mẫu | NFE/bản sinh | Lượt gọi verifier/bản sinh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 79,08% | 91,38% | 93,67% | 281/300 | 256 | 0 |
| TLC | 73,58% | 92,37% | 95,67% | 287/300 | 256 | 0 |
| ReMDM-Loop | **79,79%** | 91,42% | 94,33% | 283/300 | 512 | 0 |
| VGB | 72,67% | 92,30% | **96,33%** | 289/300 | 256 | 344,69 |
| VGB-Momentum | 78,67% | **93,50%** | **96,33%** | 289/300 | 256 | 287,66 |

VGB-Momentum hơn Base 2,67 điểm phần trăm ở pass@8 (95% CI ghép cặp
+0,67 đến +5,00). So với VGB, Momentum tăng 6,00 điểm pass@1 (95% CI
+4,12 đến +7,88), cùng đạt 289/300 ở pass@8 và giảm khoảng 17% lượt gọi
verifier. Hai biến thể cùng giải được 285 câu, mỗi biến thể giải thêm được
4 câu mà biến thể kia bỏ lỡ. Đã đối chiếu câu hỏi, prompt và đáp án chấm điểm
trên cả 40 tệp sinh. [Kết quả và khoảng tin cậy tám seed](combined-seeds-00-07.json).

#### Cùng ngân sách 2.048 lượt gọi mô hình mỗi câu

| Phương pháp | Số mẫu | Tỷ lệ có ít nhất một đáp án đúng | Lượt gọi verifier/câu |
| --- | ---: | ---: | ---: |
| Base | 8 × 256 NFE | 93,67% | 0 |
| TLC | 8 × 256 NFE | 95,67% | 0 |
| ReMDM-Loop | 4 × 512 NFE | 91,42% | 0 |
| VGB | 8 × 256 NFE | **96,33%** | 2.757,54 |
| VGB-Momentum | 8 × 256 NFE | **96,33%** | 2.301,28 |

Pass@4 của ReMDM-Loop ước lượng tỷ lệ có ít nhất một đáp án đúng khi lấy bốn
trong tám mẫu đã sinh cho mỗi câu. Ở cùng ngân sách mô hình, ReMDM-Loop thấp
hơn Base 2,24 điểm phần trăm (95% CI ghép cặp −4,38 đến −0,20). Bảng báo riêng
lượt gọi verifier vì một lượt verifier và một lượt mô hình có chi phí khác nhau.
Thời gian trung bình của từng bản sinh được ghi trong tệp tổng hợp, tính từ
thời gian đo theo batch. [So sánh cùng ngân sách và khoảng tin cậy](matched-nfe-2048-seeds-00-07.json).

Trên **bảy seed chung 0–6**, pass@4 của Base, TLC, ReMDM-Loop, VGB và
VGB-Momentum lần lượt là 91,41%, 92,16%, 91,69%, 92,50% và 93,40%.
[Bảng so sánh bảy seed chung](combined-seeds-00-06-with-momentum.json).

### Kết quả trước đó trên seed 0–3

| Phương pháp | Đúng / 1.200 | pass@1 (95% CI) | pass@4 (95% CI) | NFE/bản sinh |
| --- | ---: | ---: | ---: | ---: |
| Base | 951 | 79,25% (75,50–82,92) | 91,33% (88,00–94,33) | 256 |
| TLC | 877 | 73,08% (69,50–76,58) | 93,00% (90,00–95,67) | 256 |
| ReMDM-Loop | 959 | 79,92% (76,25–83,50) | 93,00% (90,00–95,67) | 512 |

So với Base trên cùng 300 câu và bốn seed, TLC giảm **6,17 điểm phần trăm
pass@1** (95% CI −9,33 đến −3,08), nhưng tăng **1,67 điểm pass@4**
(−1,33 đến +4,67). ReMDM-Loop tăng **0,67 điểm pass@1** (−1,50 đến +2,92)
và **1,67 điểm pass@4** (−0,67 đến +4,33), với gấp đôi NFE. Cả hai khoảng
tin cậy của chênh lệch pass@4 đều chứa 0; bốn seed chưa đủ để kết luận phương
pháp nào tốt hơn ở pass@4.

Để tham chiếu, [Bảng 1 của paper](https://arxiv.org/html/2604.09921) báo cáo
64 mẫu/câu: Base 78,8% pass@1 và 91,9% pass@4; TLC 72,7% và 92,3%. Số bốn
seed hiện tại gần các mức đó, nhưng không phải phép tái lập đầy đủ 64 seed.
Paper không có hàng ReMDM-Loop trên GSM8K theo giao thức này.

[Tệp tổng hợp seed 0–3](combined-seeds-00-03.json) chứa số liệu và khoảng tin
cậy. Dữ liệu Base, TLC và ReMDM-Loop của các seed này nằm trong `raw-00-01/`
và `raw-02-03/`.

### VGB đã chạy trước đó: chỉ để tham khảo

[Pilot VGB ngày 25/11](../modal-text-2026-11-25/summary.md) có 100 câu × 4 mẫu,
64 token và 32 NFE sampler/mẫu. VGB đạt **54,75% pass@1**, **72% pass@4**,
so với Base **56,5%** và **67%** trong *chính pilot đó*. VGB tốn trung bình
**196,18 NFE mô hình/mẫu** khi cộng verifier, so với 32 NFE của Base. Tuy
nhiên verifier VGB trong pilot này xem đáp án test khi sinh, và prompt/độ dài
khác giao thức 300 câu ở bảng chính. Đây là phép đo **oracle-assisted**, không
phải bằng chứng VGB hơn hoặc kém Base/TLC trong so sánh mù của paper.

VGB ở bảng 5 seed dùng cùng loader và prompt GSM8K, cùng checkpoint mô hình,
độ dài 256 token, block 32 và 256 NFE/bản sinh. Verifier học từ GSM8K train.

**Cập nhật 30/11/2026:** Đã train [verifier VGB](vgb-verifier-train.json) trên
workspace `optimization` bằng 2.000 câu GSM8K **train** (39.600 bản ghi train
sau khi giữ riêng 200 câu validation). Validation đạt 72,82% accuracy và Brier
0,1607 trên 4.400 bản ghi của 200 câu giữ lại. Nhãn âm được tạo bằng cách sửa
đáp án cuối trong lời giải train; verifier này đo tính hợp lý của định dạng và
tính nhất quán cục bộ, **chưa đo được đầy đủ tính đúng đắn toán học**. Nó không
dùng đáp án GSM8K test hoặc rollout của mô hình để train. Checkpoint đã lưu
trong Modal Volume tại `outputs/text/paper-vgb/verifier_train.json`; metadata
gửi job nằm trong [manifest](vgb-verifier-train-dispatch.json). Tại thời điểm
train xong, workspace `optimization` chưa dùng GPU.

Smoke VGB mù seed 0 trên **cùng 20 câu đầu** đã hoàn tất: VGB đúng 14/20,
Base 14/20, TLC 14/20 và ReMDM-Loop 15/20. VGB dùng 256 NFE mô hình và
346,95 lần gọi verifier/bản sinh; Base/TLC dùng 256 NFE, ReMDM-Loop 512 NFE.
VGB mất trung bình 9,75 giây/bản sinh ở lượt smoke. Đây chỉ là kiểm tra chức
năng với một seed, chưa là phép so sánh thống kê. [Số liệu ghép từng câu](vgb-smoke-20-comparison.json)
và [bản sinh VGB](vgb-smoke-20-generations.json) được lưu cùng báo cáo.

Lượt VGB **300 câu × seed 0–1** đã được gửi trên `optimization`, FunctionCall
`fc-01M8M8KWGS20WPEEC7NCRM991Z`; [manifest](vgb-optimization-capped-seed-00.json)
ghi đường dẫn và kiểm tra ngân sách. Trước khi gửi, GPU đã tính phí $0,23;
ước tính bảo thủ cho cả lượt với một giờ dự phòng là $24,47, dưới trần
$30/workspace. Cả seed 0 và seed 1 đã lưu đủ 300 câu.

VGB **seed 2–4** dùng cùng checkpoint verifier, batch 8 và 256 NFE mỗi bản
sinh. Job `fc-01M8MDEK4QJQP12711YY8R47CP` trên `curvature` đã hoàn tất cả ba
seed. Workspace phát sinh $7,11 GPU cho lượt này. [Thông tin job](vgb-curvature-capped-seed-02.json).

### So sánh với VGB trên 300 câu cùng seed 0

| Phương pháp | Đúng / 300 | pass@1 | NFE/bản sinh | Lượt gọi verifier/bản sinh |
| --- | ---: | ---: | ---: | ---: |
| Base | 241 | 80,33% | 256 | 0 |
| TLC | 229 | 76,33% | 256 | 0 |
| ReMDM-Loop | 241 | 80,33% | 512 | 0 |
| VGB | 218 | 72,67% | 256 | 344,44 |

Đã kiểm tra thứ tự câu hỏi, prompt và đáp án chấm điểm trùng nhau giữa bốn
phương pháp. Chênh lệch VGB so với Base là **−7,67 điểm phần trăm pass@1**
(bootstrap ghép cặp 95% CI −12,67 đến −3,00 trên 300 câu, xét riêng seed 0).
Để đo pass@4 cần đủ bốn mẫu VGB mỗi câu. [Kết quả ghép theo câu và chi phí](vgb-matched-seed-00.json).

### So sánh bốn phương pháp trên seed 0–1

| Phương pháp | Đúng / 600 | pass@1 | pass@2 |
| --- | ---: | ---: | ---: |
| Base | 473 | 78,83% | 86,33% |
| TLC | 446 | 74,33% | 86,67% |
| ReMDM-Loop | 478 | 79,67% | 86,33% |
| VGB | 446 | 74,33% | 86,00% |

Pass@2 là tỷ lệ câu có ít nhất một đáp án đúng từ hai lượt sinh.
[Số liệu và khoảng tin cậy](vgb-matched-seeds-00-01.json).

## 3. NFE, thời gian sinh và chi phí Modal

### Thống kê đầy đủ trên seed 0–7

Mỗi phương pháp sinh 2.400 lời giải từ 300 câu GSM8K. NFE được cộng từ
trường `steps` của từng bản sinh. Thời gian sinh là tổng các khoảng đo
trên từng batch, phân bổ theo số bản sinh trong batch. Tổng này đo phần
sinh và xử lý trong vòng lặp. Lượt tải mô hình, chờ GPU và ghi volume nằm
ngoài khung đo. Các workspace chạy song song nên tổng cộng dồn có thể dài
hơn thời gian chờ theo đồng hồ.

| Phương pháp | NFE mô hình/mẫu | Tổng NFE mô hình | Giây/mẫu | Phút/seed | Tổng giờ sinh | Tổng lượt gọi verifier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 256 | 614.400 | 9,00 | 45,00 | 6,000 | 0 |
| TLC | 256 | 614.400 | 8,99 | 44,96 | 5,994 | 0 |
| ReMDM-Loop | 512 | 1.228.800 | 17,24 | 86,21 | 11,495 | 0 |
| VGB | 256 | 614.400 | 9,24 | 46,18 | 6,157 | 827.262 |
| VGB-Momentum | 256 | 614.400 | 9,22 | 46,08 | 6,145 | 690.383 |
| **Tổng** | — | **3.686.400** | — | — | **35,791** | **1.517.645** |

Mỗi mẫu VGB và VGB-Momentum dùng 64 NFE cho tìm kiếm và 192 NFE để hoàn
tất token. Verifier chấm trên CPU và phát sinh **0 NFE mô hình**. ReMDM-Loop
dùng 256 NFE điền token và 256 NFE sửa token. Mỗi seed có 76.800 NFE mô
hình ở các cấu hình 256 NFE/mẫu, hoặc 153.600 NFE ở ReMDM-Loop.
[Số liệu chi tiết từng phương pháp và từng seed](cost-timing-seeds-00-07.json).

### Phí Modal theo workspace

| Workspace | Seed | GPU đã tính phí | Tổng Modal đã tính phí | Trạng thái |
| --- | --- | ---: | ---: | --- |
| `khanhvinhbuilhp` | 0–1 | 17,99 USD | 21,79 USD | Hoàn tất |
| `reinforcement` | 2–3 | 17,96 USD | 21,73 USD | Hoàn tất |
| `numerical` | 4–5 | 18,10 USD | 21,91 USD | Hoàn tất Base, TLC và ReMDM-Loop |
| `optimization` | VGB 0–1, 5–7 và thử VRPO | 12,43 USD | 15,07 USD | Hoàn tất |
| `curvature` | VGB 2–4 và đối chứng 0–3 | 16,47 USD | 19,95 USD | Hoàn tất |
| `lmc-attention` | VGB-Momentum 0–4 | 11,83 USD | 14,32 USD | Hoàn tất |
| `lmc-transformer` | VGB-Momentum 5–7 và đối chứng 4–7 | 17,20 USD | 20,81 USD | Hoàn tất |
| `khanhvinhbui0512` | Baseline 6–7 | 15,65 USD | 18,93 USD | Hoàn tất |

Chi phí GPU cho VGB seed 0–4 khoảng 12,17 USD, gồm lượt smoke trên
`optimization`. Các job bổ sung để đủ tám seed đều hoàn tất dưới trần
30 USD GPU mỗi workspace.

Lượt đã hoàn tất trên `numerical` là FunctionCall
`fc-01M8K0GNR2N3WMWQP9QSQ9XDJQ`, app
[sampling-paper-two-temperatures](https://modal.com/apps/numerical/main/deployed/sampling-paper-two-temperatures).
Job dùng tối đa một RTX PRO 6000, timeout 7 giờ. Bộ gửi job xác nhận workspace
chưa dùng GPU trước khi gửi; theo giá 3,03 USD/giờ, 7 giờ cộng 1 giờ dự phòng
cho ước tính 24,24 USD, thấp hơn giới hạn 30 USD GPU/workspace. Đây là **ước
tính có dự phòng**. Volume đã lưu sáu tệp sinh gốc và một tệp tổng hợp cho
seed 4–5.

Lượt cũ trên `rlwithnam` từng phát sinh **33,25 USD GPU** trước khi bị dừng;
nó không thuộc hai lát seed 0–3 đã ghép ở bảng trên. Không gửi thêm job GPU
vào workspace đó.
[Ảnh chụp billing theo resource và thời điểm](billing-snapshot.json) lưu các
con số gốc đã tổng hợp từ Modal CLI.

## 4. Đối chứng verifier cho VGB-Momentum

Đối chứng VGB-Momentum thay điểm của verifier đã học bằng **0,5** cho mọi
trạng thái. Cấu hình giữ nguyên 300 câu, seed 0–7, LLaDA, batch 8, hệ số
momentum `chi=1.0` và 256 NFE/mẫu (64 tìm kiếm + 192 hoàn tất). Mỗi cấu hình
có 614.400 NFE mô hình cho 2.400 bản sinh.

| Workspace | Seed đối chứng | Call ID | GPU đã tính trước khi gửi | Dự trù tổng GPU với dự phòng |
| --- | --- | --- | ---: | ---: |
| `curvature` | 0–3 | `fc-01M8PDV7CD19S49D832HT1NWJJ` | 7,11 USD | 25,29 USD |
| `lmc-transformer` | 4–7 | `fc-01M8PDV7QRQSH4QST6ZNV31QAV` | 7,82 USD | 26,00 USD |

Hai job đã hoàn tất tám seed. Tổng GPU của `curvature` là 16,47 USD và của
`lmc-transformer` là 17,20 USD, gồm các lượt đã chạy trước đó. Chi phí GPU
tăng thêm do đối chứng khoảng 18,74 USD cộng dồn trên hai workspace.
Xem manifest của [seed 0–3](vgb-momentum-constant-curvature-capped-seed-00.json)
và [seed 4–7](vgb-momentum-constant-lmc-transformer-capped-seed-04.json).

| Verifier của VGB-Momentum | Pass@1 | Pass@4 | Pass@8 | Giây/bản sinh | Tổng giờ sinh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Điểm cố định 0,5 | 79,00% | 92,78% | 95,67% | 9,18 | 6,120 |
| Verifier đã học | 78,67% | 93,50% | 96,33% | 9,22 | 6,145 |

Verifier đã học hơn đối chứng **0,67 điểm phần trăm Pass@8**, với khoảng
tin cậy ghép cặp 95% **−1,33 đến +2,67**. Chênh lệch Pass@1 là −0,33 điểm
(−2,08 đến +1,38) và Pass@4 là +0,72 điểm (−0,86 đến +2,29). Cả ba khoảng
đều chứa 0. Lượt đối chứng gán điểm hằng 674.257 lần. Verifier đã học thực
hiện 690.383 lượt chấm trên CPU. [Số liệu và khoảng tin cậy đối chứng](combined-seeds-00-07-with-constant.json).

### Trạng thái Future Plan bước 2

Lượt thử GPU so hai checkpoint đã hoàn tất trên `optimization`. Bốn nhánh
dùng cùng tám câu đầu, seed 0, cùng prompt và 256 NFE mô hình/bản sinh.

| Checkpoint | Base đúng | VGB đúng |
| --- | ---: | ---: |
| LLaDA-8B-Instruct | 5/8 | 5/8 |
| LLaDA 1.5 (VRPO) | 6/8 | 5/8 |

Sáu job cho lượt đầy đủ **300 câu × 8 seed** đã hoàn tất lúc 04:25 ngày
01/12/2026 (ICT), khoảng 3 giờ 5 phút sau khi gửi. Mỗi job sinh cả
`Feedback-Base` và `Feedback-VGB` trên một RTX PRO 6000. Hai nhánh
LLaDA-8B-Instruct dùng lại dữ liệu bước 1.

| Seed | Workspace | Modal Call ID | GPU lũy kế đã tính phí |
| --- | --- | --- | ---: |
| 0–1 | `optimization` | [`fc-01M8PTYZXM5NJ1F4GJKW2MVY8D`](../future-plan-feedback-2026-12-01/vrpo-seeds-00-01-dispatch.json) | 21,77 USD |
| 2–3 | `lmc-attention` | [`fc-01M8PTZA5DMVHE2DYH1XTMM9Y3`](../future-plan-feedback-2026-12-01/vrpo-seeds-02-03-dispatch.json) | 21,12 USD |
| 4 | `curvature` | [`fc-01M8PTZ9KKA8MST5K5A7FFNDAQ`](../future-plan-feedback-2026-12-01/vrpo-seeds-04-dispatch.json) | 21,23 USD |
| 5 | `lmc-transformer` | [`fc-01M8PTZBNDE40C0MFWP4RT8G33`](../future-plan-feedback-2026-12-01/vrpo-seeds-05-dispatch.json) | 21,98 USD |
| 6 | `teleport` | [`fc-01M8PV0KBV54FS65TFJPFBMT3R`](../future-plan-feedback-2026-12-01/vrpo-seeds-06-dispatch.json) | 20,40 USD |
| 7 | `khanhvinhbui0512` | [`fc-01M8PV0KA158E0W4HZAG3BRZ8W`](../future-plan-feedback-2026-12-01/vrpo-seeds-07-dispatch.json) | 20,42 USD |

Phí GPU tăng **37,76 USD** cộng dồn trên sáu workspace so với thời điểm
gửi job. Phí lũy kế tính từ 01/11/2026 UTC trên mỗi workspace đều dưới
30 USD. [Dữ liệu phí GPU Modal](../future-plan-feedback-2026-12-01/vrpo-full-gpu-billing.json).

Mỗi hàng dùng cùng 300 câu GSM8K, seed 0–7 và 2.400 bản sinh. Đã đối chiếu
câu hỏi, prompt, đáp án và NFE trên cả 80 tệp kết quả. Hai sampler VGB trên
checkpoint VRPO dùng đúng tệp verifier đã lưu từ bước 1 theo đối chiếu
SHA-256. ReMDM-Loop dùng 512 NFE/bản sinh. Các sampler còn lại dùng 256.

| Checkpoint | Sampler | Pass@1 | Pass@4 | Pass@8 | Đúng trong 8 mẫu | NFE/mẫu | Giây/mẫu | Giờ sinh | Tỷ lệ giải được ở 2.048 NFE/câu |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LLaDA-8B-Instruct | Base | 79,08% | 91,38% | 93,67% | 281/300 | 256 | 9,00 | 6,000 | 93,67% |
| LLaDA-8B-Instruct | TLC | 73,58% | 92,37% | 95,67% | 287/300 | 256 | 8,99 | 5,994 | 95,67% |
| LLaDA-8B-Instruct | ReMDM-Loop | 79,79% | 91,42% | 94,33% | 283/300 | 512 | 17,24 | 11,495 | 91,42% |
| LLaDA-8B-Instruct | VGB | 72,67% | 92,30% | 96,33% | 289/300 | 256 | 9,24 | 6,157 | 96,33% |
| LLaDA-8B-Instruct | VGB-Momentum | 78,67% | **93,50%** | 96,33% | 289/300 | 256 | 9,22 | 6,145 | 96,33% |
| LLaDA 1.5 (VRPO) | Base | **81,50%** | 92,90% | 95,67% | 287/300 | 256 | 9,06 | 6,038 | 95,67% |
| LLaDA 1.5 (VRPO) | TLC | 76,13% | 93,04% | **96,67%** | 290/300 | 256 | 9,04 | 6,028 | **96,67%** |
| LLaDA 1.5 (VRPO) | ReMDM-Loop | 81,21% | 90,40% | 92,67% | 278/300 | 512 | 17,37 | 11,583 | 90,40% |
| LLaDA 1.5 (VRPO) | VGB | 76,04% | 92,27% | 95,33% | 286/300 | 256 | 9,25 | 6,168 | 95,33% |
| LLaDA 1.5 (VRPO) | VGB-Momentum | 79,33% | 93,30% | **96,67%** | 290/300 | 256 | 9,28 | 6,187 | **96,67%** |

Ở cùng 2.048 NFE/câu, dùng Pass@8 cho các sampler 256 NFE/bản sinh và
Pass@4 cho ReMDM-Loop. Mỗi cấu hình 256 NFE/mẫu dùng tổng cộng 614.400 NFE.
Mỗi cấu hình ReMDM-Loop dùng 1.228.800 NFE. Năm cấu hình VRPO dùng tổng
cộng 3.686.400 NFE và 36,004 giờ sinh cộng dồn.
[Kết quả đủ hai checkpoint và năm sampler](../future-plan-feedback-2026-12-01/vrpo-with-baselines-seeds-00-07.json).

Với sampler Base, VRPO tăng Pass@1 thêm **2,42 điểm phần trăm**
(khoảng tin cậy bootstrap ghép cặp 95% từ +0,67 đến +4,17).
VGB tăng Pass@8 trên checkpoint gốc thêm **2,67 điểm** (+0,33 đến +5,00).
Trên LLaDA 1.5, VGB giảm Pass@1 **5,46 điểm** (−7,42 đến −3,46) và
chênh lệch Pass@8 là **−0,33 điểm** (−2,67 đến +2,00).
[Kết quả so sánh hai checkpoint với Base và VGB](../future-plan-feedback-2026-12-01/vrpo-2x2-seeds-00-07.json).

So với VRPO + Base, VGB-Momentum trên checkpoint gốc chênh **−2,83 điểm**
Pass@1 (−4,67 đến −1,00), **+0,60 điểm** Pass@4 (−0,85 đến +2,12) và
**+0,67 điểm** Pass@8 (−1,00 đến +2,67). Các khoảng là bootstrap ghép cặp 95%.

#### Lượt bổ sung LLaDA 1.5 (VRPO) + VGB-Momentum

Modal nhận tám job lúc 09:20 ICT ngày 01/12/2026. Mỗi job xử lý 300 câu
với một seed, 256 NFE/bản sinh, cùng verifier GSM8K train và `chi=1`
của bước 1. Dự trù GPU lũy kế đã gồm một giờ dự phòng.

Đã tải và kiểm tra đủ **8/8 seed** lúc 12:08 ICT ngày 01/12. Trên cùng
checkpoint VRPO, Momentum cao hơn VGB **3,29 điểm phần trăm Pass@1**
(khoảng tin cậy bootstrap ghép cặp 95% từ +1,50 đến +5,08) và **1,33 điểm
Pass@8** (−0,33 đến +3,33). So với VRPO + Base, chênh lệch Pass@8 là
**+1,00 điểm** (−0,67 đến +2,67).
[Kết quả đủ tám seed và khoảng tin cậy](../future-plan-feedback-2026-12-01/vrpo-with-momentum-seeds-00-07.json).

Tại mốc 11:47 ICT, lúc seed 0 còn đang chạy, Modal ghi nhận thêm
**18,53 USD GPU**. Mức lũy kế cao nhất tại mốc này là **24,41 USD** trên
`lmc-transformer`. [Dữ liệu phí GPU lúc 11:47](../future-plan-feedback-2026-12-01/vrpo-momentum-gpu-billing.json).

| Seed | Workspace | Bản ghi job Modal | Dự trù GPU lũy kế |
| --- | --- | --- | ---: |
| 0 | `optimization` | [`fc-01M8QPEDV0E5AECVSVM838DEEX`](../future-plan-feedback-2026-12-01/vrpo-momentum-seed-00-dispatch.json) | 29,34 USD |
| 1 | `lmc-attention` | [`fc-01M8QPEDV4DY266JZN1VJFD8F1`](../future-plan-feedback-2026-12-01/vrpo-momentum-seed-01-dispatch.json) | 28,70 USD |
| 2 | `curvature` | [`fc-01M8QPEDTYGN3C6QQ24K805FMN`](../future-plan-feedback-2026-12-01/vrpo-momentum-seed-02-dispatch.json) | 28,81 USD |
| 3 | `lmc-transformer` | [`fc-01M8QPEDV7EXTJG79QWV597GHX`](../future-plan-feedback-2026-12-01/vrpo-momentum-seed-03-dispatch.json) | 29,56 USD |
| 4 | `teleport` | [`fc-01M8QPEDWMQ8GTCJYZF1FCMDXE`](../future-plan-feedback-2026-12-01/vrpo-momentum-seed-04-dispatch.json) | 27,97 USD |
| 5 | `khanhvinhbui0512` | [`fc-01M8QPEDV6VYVD0AE5M7KRE6C2`](../future-plan-feedback-2026-12-01/vrpo-momentum-seed-05-dispatch.json) | 27,99 USD |
| 6 | `reinforcement` | [`fc-01M8QPEDV1T549RW2XTF4PKQZW`](../future-plan-feedback-2026-12-01/vrpo-momentum-seed-06-dispatch.json) | 25,54 USD |
| 7 | `numerical` | [`fc-01M8QPEDV4Q8MMHP9MAQS54AWZ`](../future-plan-feedback-2026-12-01/vrpo-momentum-seed-07-dispatch.json) | 25,67 USD |

#### Lượt bổ sung LLaDA 1.5 (VRPO) + TLC và ReMDM-Loop

Giao thức dùng cùng 300 câu GSM8K, seed 0–7 cho mỗi sampler, cùng prompt,
batch 8 và bản sinh dài 256 token. TLC dùng nhiệt độ token 0,8 và vị trí 1,0
với 256 NFE/bản sinh. ReMDM-Loop dùng cùng lịch 28 bước điền, 32 bước lặp
và 4 bước điền cuối mỗi block của bước 1, với 512 NFE/bản sinh.

Modal nhận tám job đầu lúc 11:59 ICT ngày 01/12/2026. ReMDM-Loop seed 7
được gửi lúc 12:07 sau khi Momentum seed 0 hoàn tất và qua kiểm tra phí
GPU. Cả hai sampler đã được gửi đủ tám seed. Log lúc 12:06 xác nhận
TLC và ReMDM-Loop đều đã bắt đầu sinh mẫu ở đúng số NFE.

Đã tải và kiểm tra đủ **8/8 seed cho cả hai sampler** lúc **15:55 ICT ngày
01/12**. Hai lượt bổ sung tạo 4.800 bản sinh với 1.843.200 NFE mô hình và
17,611 giờ sinh cộng dồn. Chi phí GPU lũy kế ở chín workspace tăng
**56,59 USD** từ các mốc gửi job. Mức lũy kế cao nhất là **29,84 USD**
trên `numerical`, dưới trần **30 USD/workspace**.
[Dữ liệu phí GPU cuối lượt](../future-plan-feedback-2026-12-01/vrpo-baselines-gpu-billing.json).

| Workspace | Sampler và seed | Bản ghi job Modal | GPU lũy kế đã tính phí |
| --- | --- | --- | ---: |
| `khanhvinhbuilhp` | ReMDM-Loop 0–1, TLC 0 | [`fc-01M8QZHQ684MKJPPFSZ1BC3TSS`](../future-plan-feedback-2026-12-01/vrpo-baselines-khanhvinhbuilhp-dispatch.json) | 29,24 USD |
| `reinforcement` | ReMDM-Loop 2–3 | [`fc-01M8QZHQ50SSAPY5GH56DMEK80`](../future-plan-feedback-2026-12-01/vrpo-baselines-reinforcement-dispatch.json) | 29,37 USD |
| `lmc-attention` | ReMDM-Loop 4 | [`fc-01M8QZHQ5MBBJVXQQXF2C8ABJP`](../future-plan-feedback-2026-12-01/vrpo-baselines-lmc-attention-dispatch.json) | 28,04 USD |
| `curvature` | ReMDM-Loop 5 | [`fc-01M8QZHRGG8KD7S34SZENMCM0J`](../future-plan-feedback-2026-12-01/vrpo-baselines-curvature-dispatch.json) | 28,14 USD |
| `lmc-transformer` | ReMDM-Loop 6 | [`fc-01M8QZHQ62H6VGJ22J1VHE5TF5`](../future-plan-feedback-2026-12-01/vrpo-baselines-lmc-transformer-dispatch.json) | 28,88 USD |
| `optimization` | ReMDM-Loop 7 | [`fc-01M8R00K2FEV0D6AQPN0JCNM1E`](../future-plan-feedback-2026-12-01/vrpo-baselines-optimization-dispatch.json) | 28,58 USD |
| `numerical` | TLC 1–3 | [`fc-01M8QZHQ5KAKSM3EFRESQZPVFH`](../future-plan-feedback-2026-12-01/vrpo-baselines-numerical-dispatch.json) | 29,84 USD |
| `teleport` | TLC 4–5 | [`fc-01M8QZHQAMSJ24F1PDN4G1S40J`](../future-plan-feedback-2026-12-01/vrpo-baselines-teleport-dispatch.json) | 27,52 USD |
| `khanhvinhbui0512` | TLC 6–7 | [`fc-01M8QZHQ6XY0BC71CZNDPGX80M`](../future-plan-feedback-2026-12-01/vrpo-baselines-khanhvinhbui0512-dispatch.json) | 27,50 USD |

Trên checkpoint VRPO, TLC và VGB-Momentum cùng đạt **96,67% Pass@8**
ở 2.048 NFE/câu. Hai sampler cùng giải 283 câu và mỗi sampler giải thêm
7 câu mà sampler kia bỏ lỡ. Momentum cao hơn TLC **3,21 điểm phần trăm
Pass@1** (khoảng tin cậy ghép cặp 95% từ +1,17 đến +5,29). TLC sinh trong
9,04 giây/mẫu với 0 lượt gọi verifier. Momentum dùng 9,28 giây/mẫu và
689.449 lượt gọi verifier trên CPU.
VRPO tăng Pass@1 của TLC **2,54 điểm phần trăm** (khoảng tin cậy ghép
cặp 95% từ +0,58 đến +4,46), còn chênh lệch Pass@8 là **+1,00 điểm**
(−1,33 đến +3,67). Với ReMDM-Loop, chênh lệch Pass@4 giữa VRPO và
checkpoint gốc là **−1,03 điểm** (−2,95 đến +0,84).

Phép so sánh RLHF theo Future Plan cần checkpoint có dữ liệu sở thích người
được xác nhận.
[Kết quả lượt thử](../future-plan-feedback-2026-12-01/vrpo-smoke-comparison.json) ·
[Giao thức bước 2](../../docs/future_plan_steps_2_3.md#step-2-feedback-training-versus-inference-guidance).

### Trạng thái Future Plan bước 3
- Future Plan bước 3 đã có [pilot maze](../future-plan-maze-2026-11-27/README.md)
  trên CPU. Denoiser maze là heuristic cố định; kết quả đó không thay thế một
  thử nghiệm với mô hình maze được huấn luyện.

## 5. Cách kiểm tra lại

```bash
python -m src.text_generation.merge_paper_slices \
  --include-vgb \
  --include-vgb-momentum \
  --slice 0:1:reports/modal-text-2026-11-29/raw-00-01 \
  --slice 2:3:reports/modal-text-2026-11-29/raw-02-03 \
  --slice 4:5:reports/modal-text-2026-11-29/raw-04-05/shared-gsm8k-300x2-numerical-seeds-04-05-2026-11-29 \
  --slice 6:7:reports/modal-text-2026-11-29/raw-06-07 \
  --output reports/modal-text-2026-11-29/combined-seeds-00-07.json

modal app logs sampling-paper-two-temperatures \
  --function-call fc-01M8K0GNR2N3WMWQP9QSQ9XDJQ --tail 30 --profile numerical
modal billing report --for 'this month' --show-resources --profile numerical

modal app logs sampling-paper-vgb \
  --function-call fc-01M8MDEK4QJQP12711YY8R47CP --tail 20 --profile curvature

modal app logs sampling-paper-vgb \
  --function-call fc-01M8N477CW91GM0PQ4CD740PDR --tail 20 --profile lmc-attention

modal app logs sampling-paper-vgb \
  --function-call fc-01M8PDV7CD19S49D832HT1NWJJ --tail 10 --profile curvature
modal app logs sampling-paper-vgb \
  --function-call fc-01M8PDV7QRQSH4QST6ZNV31QAV --tail 10 --profile lmc-transformer
```

Để gộp đối chứng, đặt các tệp sinh vào thư mục `VGB-Momentum-Constant/`
tương ứng với từng lát seed và thêm `--include-vgb-momentum-constant`.


