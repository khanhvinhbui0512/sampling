# So sánh GSM8K-100 trên Modal

Chạy trên **100 bài đầu của GSM8K test**, 4 mẫu/bài, LLaDA-8B-Instruct, seed 42, 64 token sinh, giới hạn 32 NFE sampler/mẫu. `pass@1` là tỷ lệ mẫu đúng; `pass@4` là tỷ lệ bài có ít nhất một mẫu đúng trong bốn lần. Đa dạng đếm các lời giải đúng khác nhau về mặt chữ sau chuẩn hóa đơn giản, theo từng bài.

| Phương pháp | Mẫu đúng | pass@1 | pass@4 | Lời giải đúng khác nhau | Model NFE/mẫu | Thời gian lấy mẫu |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 226/400 | 56,5% | 67% | 191 | 32 | 5,4 phút |
| ReMDM | 154/400 | 38,5% | 67% | 154 | 32 | 5,1 phút |
| Two-Temperatures (TLC) | 218/400 | 54,5% | 74% | 215 | 32 | 5,3 phút |
| VGB | 219/400 | 54,75% | 72% | 212 | 196,18 | 31,6 phút |

**Trong ba sampler không dùng đáp án lúc sinh:** Base có tỷ lệ mẫu đúng cao nhất, nhưng chỉ hơn TLC 2 điểm phần trăm. TLC có pass@4 cao nhất, hơn Base 7 điểm phần trăm, và nhiều lời giải đúng khác nhau nhất (215). ReMDM có tỷ lệ mẫu đúng thấp hơn Base 18 điểm phần trăm, dù pass@4 cùng 67%; các mẫu đúng của ReMDM đều khác nhau theo chuẩn hóa chữ dùng ở đây.

Khoảng tin cậy bootstrap 95% theo **bài toán** (20.000 lần lấy mẫu lại, seed 20261125) cho chênh lệch TLC trừ Base: pass@1 **−2 điểm** [−8,25; +4,25], pass@4 **+7 điểm** [−1; +15]. Chênh lệch ReMDM trừ Base: pass@1 **−18 điểm** [−25,5; −10,5], pass@4 **0 điểm** [−8; +8]. Đây là phân tích thăm dò trên 100 bài đầu, không phải mẫu ngẫu nhiên của toàn bộ tập test.

**VGB không thuộc so sánh mù:** verifier của nó được xem đáp án chuẩn lúc lấy mẫu. VGB dùng 12.800 NFE sampler và **65.672 NFE verifier** cho 400 mẫu, tổng **78.472 NFE** (gấp 6,13 lần mỗi phương pháp còn lại). Nó thực hiện 8.209 rollout verifier và 8.609 lượt kiểm tra đáp án. Tại mốc 12.800 NFE tổng, VGB mới hoàn thành 64 mẫu đầu theo thứ tự lưu file; ba phương pháp kia hoàn thành đủ 400 mẫu. VGB dùng 16 bước đi trên đồ thị trạng thái và 16 bước hoàn tất mỗi mẫu, theo biến thể có giới hạn ngân sách đã ghi trong JSONL.

Kiểm tra dữ liệu: cả bốn file JSONL có 400 dòng, đúng 4 dòng/bài, không có output rỗng; số mẫu đúng và tổng NFE tính lại từ JSONL khớp các file metrics.

Nguồn: [Base](gsm8k-100/base.jsonl), [ReMDM](gsm8k-100/remdm.jsonl), [TLC](gsm8k-100/two_temperatures.jsonl), [VGB](gsm8k-100/vgb.jsonl), và [metrics tổng](gsm8k-100/comparison.json). Các file nằm trong volume Modal `sampling-data` tại `/outputs/text/gsm8k-100`.
