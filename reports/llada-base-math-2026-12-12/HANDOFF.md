# Bàn giao benchmark toán LLaDA-8B-Base

**Cập nhật cuối 11:27 ICT ngày 16/12/2026.** Đã hoàn tất cả **2 tập lớn trên `GSAI-ML/LLaDA-8B-Base`**: (1) **GSM8K 300 câu × 4 seed (`0–3` = 6.000 lượt sinh)** với `gsm8k-logistic-v2.json` (+ ablation điểm hằng `0,5` Seed 0), và (2) **MATH-500 100 câu × 4 seed (`0–3` = 2.000 lượt sinh)** với `math-logistic-v2.json` — song song với pilot 8 seed (`0–7`) trên `gsm8k:8` & `math:8` và đối chứng 2 Neural Process Verifier (`Qwen/Qwen2.5-0.5B`). AIME24 và AIME25 đã kết thúc ở pilot. [Báo cáo chi tiết](README.md) · [Tổng hợp JSON cuối](final-summary.json) · [Phân tích GSM8K-300](gsm8k-300/analysis-seeds-0-3.json) · [Phân tích MATH-100](math-100/analysis-seeds-0-3.json)

## Tình trạng hiện tại

| Dataset | Đã xác minh | Việc còn lại |
| --- | --- | --- |
| **GSM8K (300 câu)** | **300/300 câu, đủ 4 seed (`0–3`), 6.000 lượt sinh** (Logistic v2) + Seed 0 Constant 0,5 | Mở rộng ablation Constant/Neural (Seeds 1–3) hoặc Seed 4–7 nếu cần |
| **MATH-500 (100 câu)** | **100/500 câu, đủ 4 seed (`0–3`), 2.000 lượt sinh** (`math-logistic-v2`) | Đủ cỡ mẫu báo cáo & bootstrap 95% CI |
| GSM8K / MATH-500 (pilot 8 câu) | 8 câu/bộ, đủ **8 seed (`0–7`)**, đối chứng Logistic v1 / Neural v1 / Logistic v2 | Hoàn tất |
| AIME24 / AIME25 | Pilot lịch sử gồm 8 câu, seed 0, 40 lượt/bộ | Đã đóng |

### Kết quả chính: GSM8K 300 câu × 4 seed (`0–3`, 1.200 lượt/phương pháp, Logistic v2)

Verifier mới cho `VGB` và `VGB-Momentum`: [gsm8k-logistic-v2.json](logistic-v2/gsm8k-logistic-v2.json) (SHA-256 `7a401c9e...`, 16.384 hashed features + bộ kiểm phương trình số học + 3.500 câu train + 384 rollout thật, 0 trùng test; train CPU 18s; Val AUROC `0,8054`, Rollout AUROC `0,5924`, Brier `0,1772` — calibrated tốt hơn `Qwen2.5-0.5B` ở rollout Brier `0,1978`).

| Phương pháp | Đúng / 1.200 | Pass@1 | Pass@2 | Pass@3 | Pass@4 | Tại 512 NFE | Tại 1.024 NFE | Parse rate | Lập luận đúng khác nhau | Thời gian (4 seed) | Lượt verifier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** | 892 | 74,33% | 82,56% | 85,92% | 87,67% | **82,56%** (2x) | **87,67%** (4x) | 98,50% | 2,56 | 12.083 s (50,4 p/seed) | 0 |
| **TLC** | 690 | 57,50% | 72,61% | 79,83% | 84,33% | 72,61% (2x) | 84,33% (4x) | 98,33% | 2,26 | 12.032 s (50,1 p/seed) | 0 |
| **ReMDM-Loop** | **917** | **76,42%** | **83,56%** | **87,00%** | **89,00%** | 76,42% (1x) | 83,56% (2x) | **98,92%** | **2,66** | 23.249 s (96,9 p/seed) | 0 |
| **VGB** (Logistic v2) | 648 | 54,00% | 70,22% | 77,83% | 83,00% | 70,22% (2x) | 83,00% (4x) | 92,00% | 2,08 | 12.396 s (51,6 p/seed) | 453.186 |
| **VGB-Momentum** (Logistic v2) | 758 | 63,17% | 77,56% | 83,50% | 86,67% | 77,56% (2x) | 86,67% (4x) | 97,42% | 2,43 | 12.311 s (51,3 p/seed) | 381.955 |

[GSM8K 300 câu @ 512 NFE](gsm8k-300/results-seeds-0-3-512nfe.json) · [GSM8K 300 câu @ 1.024 NFE](gsm8k-300/results-seeds-0-3-1024nfe.json) · [Phân tích bootstrap 95% CI](gsm8k-300/analysis-seeds-0-3.json) · [Trạng thái & records](gsm8k-300/status.json)

**Kiểm định bootstrap ghép cặp (10.000 lần lấy mẫu lại trên 300 câu, 95% CI):**
- **Ở cùng ngân sách 1.024 NFE/câu:** `Base` (4x = **87,67%**) vượt `ReMDM-Loop` (2x = **83,56%**) một cách có ý nghĩa thống kê (`ReMDM-Loop − Base = −4,11 đpt`, 95% CI `[−6,89, −1,56]`). `VGB-Momentum` (4x = **86,67%**) xếp thứ 2 ở mức đồng NFE, cao hơn `ReMDM-Loop` **+3,11 đpt** (`[−0,39, +6,61]`) và chỉ kém `Base` `−1,00 đpt` (`[−4,33, +2,33]`, không khác biệt có ý nghĩa).
- **Pass@1 (không cân bằng NFE):** chỉ `ReMDM-Loop` vượt `Base` (`+2,08 đpt`, 95% CI `[+0,00, +4,17]`) nhưng tốn gấp đôi NFE (512 vs 256) và ~1,92x thời gian GPU.
- **Nội bộ VGB & so với TLC (cùng 256 NFE):** `VGB-Momentum` vượt `VGB` **+9,17 đpt Pass@1** (`[+5,83, +12,50]`), +3,67 đpt Pass@4 (`[−0,33, +8,00]`), +5,42 đpt parse rate với ít hơn 15,7% lượt verifier; đồng thời vượt `TLC` **+5,67 đpt Pass@1** (`[+2,33, +9,08]`) và +2,33 đpt Pass@4 (`[−2,00, +6,67]`).

#### Ablation điểm hằng `0,5` trên GSM8K 300 câu — Seed 0 (đang mở rộng lên Seeds 1–3 + Neural v1 khi có workspace mới)

| Phương pháp & Verifier (Seed 0, 300 câu) | Đúng / 300 | Pass@1 | Parse rate | Thời gian | Lượt verifier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 222 | 74,00% | 98,00% | 3.040,0 s | 0 |
| **VGB-Momentum (Constant 0,5)** ([constant-0.5.json](ablations/constant-0.5.json)) | **194** | **64,67%** | **99,00%** | 3.084,9 s | 94.790 |
| VGB-Momentum (`gsm8k-logistic-v2.json`) | 184 | 61,33% | 96,67% | 3.068,4 s | 94.951 |

Bootstrap ghép cặp Seed 0 (300 câu): `Constant 0,5 − Base = −9,33 đpt` (95% CI `[−15,00, −4,00]`, có ý nghĩa thống kê); `Logistic v2 − Constant 0,5 = −3,33 đpt` (`[−9,00, +2,33]`). Kết quả này tách biến trực tiếp: phần lớn độ tụt Pass@1 của `VGB-Momentum` trên `LLaDA-8B-Base` xảy ra ngay cả với điểm hằng không nhiễu (ngược với `LLaDA-8B-Instruct` nơi `Constant 0,5` ngang `Base` 79,00% vs 79,08%). [Seed 0 Constant JSON](ablations/gsm8k300-constant-seed0.json)

#### So sánh trực tiếp `LLaDA-8B-Base` (2-shot) vs `LLaDA-8B-Instruct` (0-shot) trên cùng 300 câu GSM8K, 4 seed (`0–3`)

Khác với nhận xét nhiễu trên 8 câu pilot, trên đủ **300 câu × 4 seed**, `LLaDA-8B-Instruct` ([báo cáo cũ](../modal-text-2026-11-29/REPORT.md)) vượt `LLaDA-8B-Base` ở cả 5 phương pháp, và khoảng cách giãn rộng mạnh ở các sampler nhiễu/dẫn hướng (TLC, VGB, VGB-Momentum) do phân phối của mô hình Base có entropy cao hơn nhiều so với bản Instruct:

| Phương pháp | Base Pass@1 | Instruct Pass@1 | Chênh Pass@1 | Base Pass@4 | Instruct Pass@4 | Chênh Pass@4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 74,33% | 79,25% | −4,92 đpt | 87,67% | 91,33% | −3,67 đpt |
| TLC | 57,50% | 73,08% | −15,58 đpt | 84,33% | 93,00% | −8,67 đpt |
| ReMDM-Loop | 76,42% | 79,92% | −3,50 đpt | 89,00% | 93,00% | −4,00 đpt |
| VGB | 54,00% | 73,75% | −19,75 đpt | 83,00% | 93,00% | −10,00 đpt |
| VGB-Momentum | 63,17% | 79,33% | −16,17 đpt | 86,67% | 94,00% | −7,33 đpt |

### Kết quả chính: MATH-500 100 câu × 4 seed (`0–3`, 400 lượt/phương pháp = 2.000 lượt, `math-logistic-v2`)

Verifier cho `VGB` và `VGB-Momentum`: [math-logistic-v2.json](logistic-v2/math-logistic-v2.json) (SHA-256 `6edc12aa…`, train CPU 24 s từ 3.500 câu MATH train lọc sạch trùng test + 192 rollout thật). Chấm tương đương ký hiệu bằng `Math-Verify`.

| Phương pháp | Đúng / 400 | Pass@1 | Pass@2 | Pass@3 | Pass@4 *(Giải / 100)* | Tại 1.024 NFE | Tại 2.048 NFE | Parse rate | Lập luận đúng khác nhau | Thời gian (4 seed) | Lượt verifier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** (512 NFE) | 132 | 33,00% | 41,83% | **47,00%** | **51,00%** (51/100) | **41,83%** (2x) | **51,00%** (4x) | 87,75% | 1,18 | 16.073 s (67,0 p/seed) | 0 |
| **TLC** (512 NFE) | 93 | 23,25% | 31,17% | 36,75% | 41,00% (41/100) | 31,17% (2x) | 41,00% (4x) | 88,50% | 0,92 | 15.963 s (66,5 p/seed) | 0 |
| **ReMDM-Loop** (1.024 NFE) | **136** | **34,00%** | **42,17%** | 45,75% | 48,00% (48/100) | 34,00% (1x) | 42,17% (2x) | 87,75% | **1,22** | 30.709 s (128,0 p/seed) | 0 |
| **VGB** (`math-logistic-v2`) | 89 | 22,25% | 33,17% | 39,50% | 44,00% (44/100) | 33,17% (2x) | 44,00% (4x) | 75,25% | 0,88 | 16.251 s (67,7 p/seed) | 286.026 |
| **VGB-Momentum** (`math-logistic-v2`) | 110 | 27,50% | 37,33% | 43,00% | 47,00% (47/100) | 37,33% (2x) | 47,00% (4x) | **89,25%** | 1,07 | 16.137 s (67,2 p/seed) | 242.439 |

[MATH-100 @ 1.024 NFE](math-100/results-seeds-0-3-1024nfe.json) · [MATH-100 @ 2.048 NFE](math-100/results-seeds-0-3-2048nfe.json) · [Phân tích bootstrap 95% CI](math-100/analysis-seeds-0-3.json) · [Trạng thái & billing](math-100/status.json)

**Kiểm định bootstrap ghép cặp (10.000 lần trên 100 câu, 95% CI):**
- **Ở cùng 2.048 NFE/câu:** `Base` (4x = **51,00%**) vượt `ReMDM-Loop` (2x = `42,17%`) có ý nghĩa thống kê (`ReMDM-Loop − Base = −8,83 đpt`, 95% CI `[−15,50, −2,67]`) và vượt `TLC` (`−10,00 đpt`, `[−19,00, −2,00]`). **`VGB-Momentum`** (4x = **47,00%**) đứng thứ 2 ở cả 1.024 NFE (`37,33%`) lẫn 2.048 NFE (`47,00%`), vượt `ReMDM-Loop` **+4,83 đpt** (`[−1,50, +11,50]`), vượt `TLC` **+6,00 đpt** (`[−2,00, +15,00]`), và đạt **parse rate cao nhất (89,25%)**.
- **Trong nhóm 512 NFE:** `VGB-Momentum` vượt rõ `VGB` (**+5,25 đpt Pass@1**, `[+0,50, +10,25]`; +14,00 đpt parse rate; giảm 15,2% lượt gọi verifier).
- **Chi phí Modal 4 workspace MATH-100 (107,24 / 120,00 USD, `billed_cost = 0,00 USD`, `active_tasks = 0`):** `neuraltangent` 27,03 USD (còn 2,97), `aopssearch1` 26,08 USD (còn 3,92), `conversationlaws` 27,56 USD (còn 2,44), `convexrefomulation` 26,57 USD (còn 3,43). Tổng dư 12,76 USD.

### Kết quả pilot GSM8K (8 câu × đủ 8 seed `0–7`, 64 lượt/phương pháp)

| Phương pháp | Đúng | Pass@1 | Pass@2 | Pass@4 | Pass@5 | Pass@8 | Tại 1.024 NFE | Tại 2.048 NFE | Parse rate | Lượt verifier | Thời gian sinh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 54/64 | 84,38% | 92,86% | 97,32% | 98,66% | **100,00%** | **97,32%** (4x) | **100,00%** (8x) | 96,88% | 0 | 805,4 s |
| TLC | 36/64 | 56,25% | 68,75% | 79,46% | 82,37% | 87,50% | 79,46% (4x) | 87,50% (8x) | 98,44% | 0 | 707,0 s |
| ReMDM-Loop | **59/64** | **92,19%** | **97,32%** | **99,82%** | **100,00%** | **100,00%** | **97,32%** (2x) | 99,82% (4x) | **100,00%** | 0 | 1.333,6 s |
| VGB | 33/64 | 51,56% | 69,64% | 88,93% | 93,53% | **100,00%** | 88,93% (4x) | **100,00%** (8x) | 87,50% | 24.100 | 722,4 s |
| VGB-Momentum | 42/64 | 65,62% | 83,48% | 93,57% | 95,31% | **100,00%** | 93,57% (4x) | **100,00%** (8x) | 95,31% | 20.448 | 705,6 s |

[GSM8K 8 seed @ 1.024 NFE](pilot-8seeds/gsm8k8-results-8seeds-1024nfe.json) · [GSM8K 8 seed @ 2.048 NFE](pilot-8seeds/gsm8k8-results-8seeds-2048nfe.json)

### Kết quả pilot MATH-500 (8 câu × đủ 8 seed `0–7`, 64 lượt/phương pháp)

| Phương pháp | Đúng | Pass@1 | Pass@2 | Pass@4 | Pass@5 | Pass@8 | Tại 2.048 NFE | Tại 4.096 NFE | Parse rate | Lượt verifier | Thời gian sinh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 28/64 | 43,75% | 54,02% | 59,82% | 61,16% | 62,50% | 59,82% (4x) | 62,50% (8x) | 87,50% | 0 | 2.483,0 s |
| TLC | 25/64 | 39,06% | 52,23% | 61,25% | 62,28% | 62,50% | 61,25% (4x) | 62,50% (8x) | 90,62% | 0 | 2.404,6 s |
| ReMDM-Loop | **30/64** | **46,88%** | **57,14%** | 61,61% | 62,28% | 62,50% | 57,14% (2x) | 61,61% (4x) | **98,44%** | 0 | 4.624,8 s |
| VGB | 14/64 | 21,88% | 31,25% | 40,89% | 43,97% | 50,00% | 40,89% (4x) | 50,00% (8x) | 76,56% | 46.354 | 2.442,3 s |
| VGB-Momentum | 23/64 | 35,94% | 49,55% | **62,14%** | **65,62%** | **75,00%** | **62,14%** (4x) | **75,00%** (8x) | 84,38% | 39.167 | 2.459,0 s |

[MATH-500 8 seed @ 2.048 NFE](pilot-8seeds/math8-results-8seeds-2048nfe.json) · [MATH-500 8 seed @ 4.096 NFE](pilot-8seeds/math8-results-8seeds-4096nfe.json)

### Đối chứng Neural Process Verifier mới (`Qwen/Qwen2.5-0.5B`, 8 seed `0–7`)

Đã train riêng 2 neural verifier (`gsm8k-neural-v1`: val acc 92,13%, AUROC 0,960, Brier 0,0627; `math-neural-v1`: val acc 82,28%, AUROC 0,905, Brier 0,1226, rollout pairwise 70,31%) từ tập `train` đã lọc sạch trùng test + 576 rollout thật (`384` GSM8K + `192` MATH) và chạy lại `VGB` & `VGB-Momentum` trên đúng 8 câu × 8 seed:

| Bộ dữ liệu | Phương pháp & Verifier | Đúng | Pass@1 | Pass@2 | Pass@4 | Pass@5 | Pass@8 | Parse rate | Thời gian (8 seed) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | VGB (logistic cũ) | 33/64 | 51,56% | 69,64% | 88,93% | 93,53% | 100,00% | 87,50% | 722,4 s |
| GSM8K | **VGB (`gsm8k-neural-v1`)** | **34/64** | **53,12%** | 67,41% | 79,46% | 82,37% | 87,50% | **90,62%** | 794,0 s |
| GSM8K | VGB-Momentum (logistic cũ) | 42/64 | 65,62% | 83,48% | 93,57% | 95,31% | 100,00% | 95,31% | 705,6 s |
| GSM8K | **VGB-Momentum (`gsm8k-neural-v1`)** | **45/64** | **70,31%** | **84,82%** | 93,39% | 95,31% | **100,00%** | 95,31% | 724,4 s |
| MATH-500 | VGB (logistic cũ, zero-shot) | 14/64 | 21,88% | 31,25% | 40,89% | 43,97% | 50,00% | 76,56% | 2.442,3 s |
| MATH-500 | **VGB (`math-neural-v1`)** | **16/64** | **25,00%** | **33,48%** | **42,68%** | **45,09%** | 50,00% | 67,19% | 2.580,3 s |
| MATH-500 | **VGB (`math-logistic-v2`, CPU)** | **21/64** | **32,81%** | **43,75%** | **53,39%** | **56,47%** | **62,50%** | 75,00% | 2.449,6 s |
| MATH-500 | VGB-Momentum (logistic cũ, zero-shot) | 23/64 | 35,94% | 49,55% | 62,14% | 65,62% | 75,00% | 84,38% | 2.459,0 s |
| MATH-500 | **VGB-Momentum (`math-neural-v1`)** | 19/64 | 29,69% | 40,62% | 52,68% | 56,25% | 62,50% | 87,50% | 2.563,1 s |
| MATH-500 | **VGB-Momentum (`math-logistic-v2`, CPU)** | **26/64** | **40,62%** | **54,46%** | **65,89%** | **68,97%** | **75,00%** | **92,19%** | 2.417,9 s |

[Trạng thái & chỉ số neural verifier](neural-verifiers/eval-8seeds/status.json) · [MATH logistic v2 @ 2.048 NFE](ablations/math8-logistic-v2-8seeds-2048nfe.json) · [MATH logistic v2 @ 4.096 NFE](ablations/math8-logistic-v2-8seeds-4096nfe.json) · [GSM8K neural 8 seed](neural-verifiers/eval-8seeds/gsm8k8-neural-v1-8seeds-2048nfe.json) · [MATH neural 8 seed](neural-verifiers/eval-8seeds/math8-neural-v1-8seeds-4096nfe.json)

**Nhận xét chính trên đủ 8 seed (`0–7`, 8 câu/bộ):**
- **GSM8K:** ReMDM-Loop dẫn đầu Pass@1 (92,19%) và parse rate (100,0%). Tại cùng **1.024 NFE/câu**, **Base (4x)** hòa **ReMDM-Loop (2x)** ở **97,32%**, tiếp theo là **VGB-Momentum (93,57%)**. Tại **2.048 NFE/câu**, Base, VGB và VGB-Momentum cùng đạt **100,00%** (8x), ReMDM-Loop đạt **99,82%** (4x).
- **MATH-500:** ReMDM-Loop vẫn dẫn đầu Pass@1 (46,88%) và parse rate (98,44%), nhưng **VGB-Momentum dẫn đầu toàn bộ các chỉ số đa lượt và đồng ngân sách NFE**: **Pass@4 = 62,14%** (tại 2.048 NFE), **Pass@5 = 65,62%**, và **Pass@8 = 75,00%** (tại 4.096 NFE, giải được 6/8 câu — là phương pháp duy nhất giải được `math-394` đồng thời giải được `math-377`). Hai câu `math-361` và `math-104` chưa phương pháp nào giải được trong 40 lượt sinh.

- **Neural verifier mới (`Qwen/Qwen2.5-0.5B`):** Overhead chạy trên GPU rất nhỏ (+2,7% đến +5,6% thời gian). Trên **GSM8K**, `gsm8k-neural-v1` kéo **VGB-Momentum Pass@1 tăng +4,69 đpt** (65,62% → 70,31%, giữ Pass@8 = 100%) và kéo **VGB Pass@1 tăng +1,56 đpt** (parse rate +3,12 đpt). Trên **MATH-500**, `math-neural-v1` nâng **VGB** ở cả Pass@1/2/4/5 (+3,12 đpt Pass@1) và tăng parse rate VGB-Momentum lên 87,50%, nhưng VGB-Momentum Pass@1 giảm từ 35,94% → 29,69% (do `math-394` giảm 1/8 → 0/8). Nguyên nhân chính là AUROC trên rollout bán phần thật của `LLaDA-8B-Base` mới đạt ~0,595 (dù AUROC trên mẫu nhiễu tổng hợp đạt 0,905–0,960).

### Đối soát Modal tháng 12/2026 — 4 workspace mới (cập nhật 20:00 ICT ngày 15/12/2026)

Đã khai thác **97,8% (88,06 / 90,00 USD)** credit miễn phí trên 3 workspace hoạt động cho trọn 4 seed GSM8K-300 + `VGB-Momentum-Constant (0,5)` Seed 0 + đủ 8 seed `math:8` với `math-logistic-v2.json`: **0 job đang chạy**, **`billed_cost = 0,00 USD`**:

| Profile (mới) | Đã dùng tháng 12 | Credit còn lại | `billed_cost` | Active tasks | Ghi chú |
| --- | ---: | ---: | ---: | ---: | --- |
| `trainmodel` | 29,24 USD | **0,76 USD** | 0,00 USD | 0 | Xong GSM8K-300 + `math:8` v2 Seeds 0–3 |
| `finetunellm` | 29,45 USD | **0,55 USD** | 0,00 USD | 0 | Xong GSM8K-300 + GSM8K-300 Constant Seed 0 |
| `bichkieunguyen0937` | 29,37 USD | **0,63 USD** | 0,00 USD | 0 | Xong GSM8K-300 + `math:8` v2 Seeds 4–7 |
| `pretrained` | 0,01 USD | **29,99 USD** | 0,00 USD | 0 | Cần thêm thẻ thanh toán trong Modal để mở GPU RTX-PRO-6000 |
| **Tổng (4 workspace mới)** | **88,07 USD** | **31,93 USD** | **0,00 USD** | **0** | Còn 29,99 USD trên `pretrained` (đủ chạy nốt toàn bộ Ablation GSM8K-300 Base ~23,3 USD) |

[Trạng thái & đối soát GSM8K-300](gsm8k-300/status.json) · [Chi tiết Logistic v2](logistic-v2/summary.json)

### Đối soát lịch sử 10 workspace cũ (snapshot 17:40 ICT ngày 14/12/2026, không đụng vào khi chạy GSM8K-300)

Các workspace Starter của Modal cấp **30 USD/tháng** credit miễn phí theo chu kỳ lịch tháng (reset ngày `2026-12-01`). Đối soát cuối lúc 17:40 ICT ngày 14/12 sau khi hoàn tất 576 rollout thật (15,93 USD), train 2 neural verifier `Qwen2.5-0.5B` (1,24 USD), và chạy đối chứng 8 seed cho GSM8K (1,88 USD) & MATH-500 (5,82 USD) (`billed_cost = 0,00 USD`, `active_tasks = 0`), tổng credit miễn phí tháng 12 còn lại trên 10 workspace là **152,10 USD**:

| Profile | Đã dùng tháng 12 | Credit còn lại | `billed_cost` | Active tasks |
| --- | ---: | ---: | ---: | ---: |
| `rlwithnam` | 5,38 USD | **24,62 USD** | 0,00 USD | 0 |
| `lmc-attention` | 13,17 USD | **16,83 USD** | 0,00 USD | 0 |
| `numerical` | 14,20 USD | **15,80 USD** | 0,00 USD | 0 |
| `reinforcement` | 14,35 USD | **15,65 USD** | 0,00 USD | 0 |
| `lmc-transformer` | 14,82 USD | **15,18 USD** | 0,00 USD | 0 |
| `optimization` | 14,89 USD | **15,11 USD** | 0,00 USD | 0 |
| `khanhvinhbuilhp` | 14,94 USD | **15,06 USD** | 0,00 USD | 0 |
| `curvature` | 15,55 USD | **14,45 USD** | 0,00 USD | 0 |
| `teleport` | 17,30 USD | **12,70 USD** | 0,00 USD | 0 |
| `khanhvinhbui0512` | 23,30 USD | **6,70 USD** | 0,00 USD | 0 |
| **Tổng (10 workspace)** | **147,90 USD** | **152,10 USD** | **0,00 USD** | **0** |

[Snapshot credit tháng 12](monthly-credits-2026-12.json) · [Nhật ký neural verifier](neural-verifiers/eval-8seeds/status.json) · [Nhật ký 8 seed](pilot-8seeds/status.json) · [Nhật ký MATH-500 seed 1–4](handoff-runs/status.json)

## Tiến độ các nhiệm vụ

1. **Chuẩn bị workspace & verifier.** **Đã hoàn tất** (verifier logistic cũ SHA-256 `e7d92a0e...`, 2 neural verifier mới `gsm8k-neural-v1` & `math-neural-v1`, và `math-verify==0.9.0` trong env `sampling`).
2. **Hoàn tất pilot GSM8K & MATH-500 đủ 8 seed (`0–7`) + đối chứng 2 neural verifier mới.** **Đã hoàn tất** (đủ 5 phương pháp × 8 seed gốc + 2 phương pháp VGB × 8 seed với neural verifier mới cho cả 2 bộ).
3. **Chuẩn bị chạy tập lớn có thể tiếp tục sau gián đoạn & hỗ trợ neural verifier theo từng task.** **Đã hoàn tất và kiểm thử (20/20 unit test pass):**
   - [math_base_benchmark.py](../../src/text_generation/math_base_benchmark.py) & [neural_verifier.py](../../src/text_generation/neural_verifier.py): tách thư mục output `<dataset>-<count>`, lưu & commit từng lô theo ID câu hỏi (`seed-XX.batches/batch-SSSS-EEEE.json`), RNG xác định theo lô (`batch_rng_seed`), tự động resume, CLI `--merge`, và tải verifier riêng từng task (`--verifier-path DATASET=PATH`).
   - [run_math_base.py](../../modal/run_math_base.py) & [dispatch_math_base.py](../../modal/dispatch_math_base.py): hỗ trợ `--question-start` / `--question-end`, `--collect-rollouts`, `--train-neural-verifier`, và khóa trần ngân sách theo tổng credit compute tháng (4,0244 USD/h gồm GPU + 8 vCPU + 32 GiB RAM) để giữ `billed_cost = 0,00 USD`.
4. **Chạy tập lớn:**
   - **GSM8K 300 câu × 4 seed (`0–3`):** **Đã hoàn tất** (6.000 lượt sinh, 79,68 USD trên 3 workspace mới `trainmodel`, `finetunellm`, `bichkieunguyen0937`, `billed_cost = 0,00 USD`).
   - **Mở rộng GSM8K 300 câu lên Seed 4–5 (~40 USD):** có thể chạy ngay khi thêm thẻ thanh toán cho `pretrained` (29,99 USD) kết hợp 10,32 USD dư trên 3 workspace còn lại.
   - **Mở rộng lên 8 seed (`0–7`, thêm ~40 USD cho Seed 6–7) hoặc MATH-500 500 câu:** cần người dùng cấp thêm workspace mới hoặc cho phép dùng lại các workspace cũ đang rảnh.

## Cấu hình cần tái lập

- Model `GSAI-ML/LLaDA-8B-Base`, revision `0f2787f2d87eac5eed8a087d5ecd24277e6255b2`, BF16, batch size 8, block size 32, prompt two-shot và thứ tự câu cố định trong [math_base_benchmark.py](../../src/text_generation/math_base_benchmark.py).
- GSM8K dùng 256 NFE/mẫu (ReMDM-Loop dùng 512); MATH-500 dùng 512 NFE/mẫu (ReMDM-Loop dùng 1.024).
- Verifier Logistic Regression v2 (train CPU, 16.384 features, 0 trùng test):
  - GSM8K: [gsm8k-logistic-v2.json](logistic-v2/gsm8k-logistic-v2.json), SHA-256 `7a401c9e868f00e206f4422797f892b21e96f98fcecd9821ff20bfb9287ee3de`.
  - MATH: [math-logistic-v2.json](logistic-v2/math-logistic-v2.json), SHA-256 `6edc12aa0e31b8f3dfcd34c8f51d4bd6edc6be3ec4274b2cc976e1e0775193fd`.
- Verifier logistic cũ: [verifier_train.json](verifier_train.json), SHA-256 `e7d92a0e8cb804ca3b6a2acb03566b64ef3673c2a1824952efe7ca7a69f92231`.
- Verifier neural mới (`Qwen/Qwen2.5-0.5B`, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`):
  - GSM8K: [gsm8k-neural-v1/manifest.json](neural-verifiers/gsm8k-neural-v1/manifest.json), manifest SHA-256 `950f32e8...`, weights SHA-256 `a20a7a35...`.
  - MATH: [math-neural-v1/manifest.json](neural-verifiers/math-neural-v1/manifest.json), manifest SHA-256 `7aad8039...`, weights SHA-256 `4eb58b4e...` (lưu nguyên vẹn trên volume `khanhvinhbui0512`).

[Hướng dẫn bộ chấm & ghép lô](../../src/text_generation/README.md#llada-8b-base-math-comparison)
