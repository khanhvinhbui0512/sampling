# Kiểm tra distinct valid + pass95 trong results1.json

Dữ liệu: 4 setting, 6 phương pháp, 6.695 output cho mỗi run.

**Chưa thể xác định số phân tử distinct valid + pass95 ở cùng ngân sách tính toán cho cả 6 phương pháp từ file tổng hợp này.** File không lưu giao giữa distinct và pass95; tổng chi phí của các run khác nhau; NFE hiện tại chưa tính chi phí verifier và reward oracle.

## Định nghĩa

`pass95` trong repo là valid và QED >= 0.5614854131280362. Ngưỡng được dùng cho percentile 95 của QED; không phải QED >= 0.95. Khi reward_mode = quantile_indicator, reward bằng 1 khi đạt ngưỡng và bằng 0 nếu không đạt.

Metric cần kiểm tra là số canonical SMILES khác nhau trong các output valid đạt ngưỡng. Deduplicate sau khi lọc pass95; không suy ra bằng cách nhân số unique_valid với pass95 hay tỷ lệ unique trên toàn bộ valid.

## Số distinct valid + pass95 trên toàn bộ từng run

Khoảng là cận dưới–trên từ các số tổng hợp, không phải khoảng tin cậy thống kê. Giá trị đơn là số đếm xác định chính xác từ summary.

| Phương pháp | 25000-200 | 25000-100 | 50000-200 | 40000-200 |
|---|---:|---:|---:|---:|
| Base | 1–193 | 1–210 | 32–190 | 10–295 |
| BoN | 2,143–2,611 | 2,201–2,711 | 2,288–2,597 | 2,533–3,352 |
| VGR | 2,201–2,855 | 1,340–1,616 | 1,168–1,411 | 1,026–1,986 |
| VGB | 3,238–4,282 | 3,152–4,007 | 3,244–4,165 | 3,153–4,089 |
| VGB-Momentum | 3,902–4,290 | 3,926–4,309 | 3,916–4,372 | 3,928–4,296 |
| CARS | 4,555 | 4,634 | 2,724 | 5,095 |

CARS có pass95_count = valid trong cả 4 setting, vì vậy số distinct pass95 bằng unique_valid. Với các phương pháp khác, summary chưa chỉ ra phân tử nào bị trùng trong tập pass95.

Đặt H = round(num_samples * pass95), V = valid, U = unique_valid và L = V - H. Vì một canonical molecule có QED xác định, hai tập phân tử pass và không pass tách biệt. Với D là số distinct pass95:

- D_min = max(1 nếu H > 0, U - L).
- D_max = min(H, U - (1 nếu L > 0)).

Các cận này tận dụng đầy đủ V, U và H nhưng không xác định được thứ tự output hoặc chi phí của từng mẫu.

## Tổng chi phí model NFE thực đo của từng run

C = num_samples * nfe_mean. Tất cả tích này khôi phục số nguyên trong sai số làm tròn của JSON.

| Phương pháp | 25000-200 | 25000-100 | 50000-200 | 40000-200 |
|---|---:|---:|---:|---:|
| Base | 214,240 | 214,240 | 214,240 | 214,240 |
| BoN | 3,427,840 | 3,427,840 | 3,427,840 | 3,427,840 |
| VGR | 214,240 | 214,240 | 214,240 | 214,240 |
| VGB | 3,360,260 | 3,375,626 | 3,372,012 | 3,355,306 |
| VGB-Momentum | 2,007,759 | 2,033,206 | 2,096,627 | 1,905,699 |
| CARS | 1,263,112 | 1,261,246 | 1,512,697 | 991,748 |

Cùng số output hoặc cùng max_steps_multiplier không có nghĩa là cùng chi phí thực tế. CARS dùng cache chung nên forward/steps cũng khác actual model NFE.

## Hiệu suất quan sát: 10^6 * D / C

Bảng sau chuẩn hóa tỷ lệ distinct pass95 trên tổng model NFE của từng run. Đây **không phải** số distinct đã đo tại ngân sách cố định 1 triệu NFE. Không được ngoại suy tuyến tính số distinct khi tăng hoặc giảm budget: trùng lặp và cache thay đổi theo số mẫu.

| Phương pháp | 25000-200 | 25000-100 | 50000-200 | 40000-200 |
|---|---:|---:|---:|---:|
| Base | 5–901 | 5–980 | 149–887 | 47–1,377 |
| BoN | 625–762 | 642–791 | 667–758 | 739–978 |
| VGR | 10,274–13,326 | 6,255–7,543 | 5,452–6,586 | 4,789–9,270 |
| VGB | 964–1,274 | 934–1,187 | 962–1,235 | 940–1,219 |
| VGB-Momentum | 1,943–2,137 | 1,931–2,119 | 1,868–2,085 | 2,061–2,254 |
| CARS | 3,606 | 3,674 | 1,801 | 5,137 |

Theo tỷ lệ quan sát này:

- VGR có cận dưới cao hơn cận trên của mọi phương pháp khác ở 25000-200, 25000-100 và 50000-200.
- 40000-200: khoảng VGR chồng lên giá trị CARS, chưa xác định được phương pháp nào cao hơn.
- CARS cao hơn VGB-Momentum ở hai setting 25000 và 40000-200; VGB-Momentum cao hơn CARS ở 50000-200.

Đây chỉ là so sánh tỷ lệ trên model NFE được log. Chưa phải kết luận về hiệu quả ở cùng tổng computation cost.

## Những kết luận có thể xác nhận ở cùng model NFE

Base và VGR đều tiêu tốn đúng 214.240 model NFE trong mỗi setting. Cận dưới của số distinct pass95 của VGR lớn hơn cận trên của Base ở cả 4 setting. Vì vậy VGR hơn Base tại ngân sách này nếu chỉ tính model NFE. Tổng compute vẫn khác nhau vì VGR gọi verifier.

## Chi phí còn thiếu trong nfe

`src/algorithms/vgr.py` tăng stats.nfe sau mỗi bước model, còn values_for_states gọi verifier cho các child states. Các lượt verifier này chưa cộng vào nfe. Các phương pháp VGB cũng gọi verifier. CARS không dùng learned verifier, nhưng có nhiều lần kiểm tra reward/QED, gồm cả terminal sibling pruning, chưa được biểu diễn trong model NFE.

Với L_f=8, K=8 và chuỗi 32 vị trí trong config hiện tại, VGR có thể chấm tới 1.824 child states mỗi output (một số terminal states được chấm reward trực tiếp). NFE=32 vì vậy chưa đại diện cho toàn bộ chi phí tính toán.

## Dữ liệu cần để đo chính xác ở cùng computation cost

Cần output JSONL có canonical_smiles, qed và chi phí, cùng thứ tự/điểm hoàn tất thực tế hoặc checkpoint theo batch. Tích lũy mọi chi phí, gồm các lần thất bại và các candidate BoN, rồi đếm tập canonical SMILES valid đạt ngưỡng đã hoàn tất trước budget B. Với CARS, giữ nguyên thứ tự thực thi và tính cả việc xây cache; không shuffle hay bỏ các output thất bại.

Chọn rõ model NFE hay tổng compute. Nếu dùng tổng compute, cần thời gian trên cùng phần cứng hoặc FLOPs/counters cho model, verifier và reward oracle. Nếu muốn quy đổi verifier sang model NFE, cần hệ số chi phí được đo thay vì giả định bằng nhau.

Workspace hiện không có output JSONL, model weights hay dataset để thực hiện phép đếm này. Các đường dẫn output /mnt/data2/vinhbk/sampling-{25000,50000,40000}/outputs/qm9 không tồn tại trong môi trường hiện tại.

Nguồn code: src/qm9/task.py (row_info, metrics), src/algorithms/vgr.py, src/algorithms/algorithm_utils.py (values_for_states), src/algorithms/cars.py. Số liệu CSV đi kèm chứa toàn bộ 24 run, cận đếm và chi phí.
