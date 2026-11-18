# Kết quả Modal run ap-BPlosVSuPFyIKs0tS9V6Cg

- Trạng thái: completed; đúng function call `fc-01M7M28192YSK45VVCFK8XWQFP` và input `in-01M7M28199F6M06YE25XTJDB8D`.
- App: https://modal.com/apps/teleport/main/ap-BPlosVSuPFyIKs0tS9V6Cg
- Volume: `sampling-data`, thư mục `/outputs/modal/`.
- Mỗi phương pháp có 6.695 mẫu. Pass95: valid và QED >= 0.5614854131280362.
- Đã đối chiếu metrics trong từng log tải từ volume với metrics của function call được yêu cầu; tính lại các số đếm và tổng model NFE từ JSONL.

| Phương pháp | Valid (%) | Pass95 (%) | Pass95 count | Unique valid | Unique valid + pass95 | NFE/mẫu | Tổng model NFE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 58.54 | 3.21 | 215 | 3,466 | 213 | 32.00 | 214,240 |
| BoN | 74.41 | 39.45 | 2,641 | 4,508 | 2,390 | 512.00 | 3,427,840 |
| VGR | 88.59 | 25.06 | 1,678 | 5,635 | 1,509 | 32.00 | 214,240 |
| VGB | 80.15 | 63.82 | 4,273 | 4,381 | 3,333 | 501.99 | 3,360,798 |
| VGB-Momentum | 93.50 | 88.05 | 5,895 | 4,351 | 3,993 | 301.19 | 2,016,442 |

Các run có cùng số mẫu nhưng tổng chi phí khác nhau. Bảng này chưa phải so sánh tại cùng computation cost. Model NFE chưa bao gồm chi phí verifier.

## File đã lưu

- `metrics.json`: toàn bộ chỉ số gốc của cả 5 phương pháp.
- `metrics.csv`: bảng chỉ số chính và các số đếm được tính lại.
- `outputs/`: 5 file JSONL và 5 log đầy đủ lấy từ volume.
- `metrics.log`, `commands.log`, `tail.log`: log của đúng function call từ Modal.
- `status.json`: trạng thái function call và metadata file trên volume.
- `download_manifest.json`: đường dẫn nguồn, kích thước và SHA-256 của 10 file đã tải.
