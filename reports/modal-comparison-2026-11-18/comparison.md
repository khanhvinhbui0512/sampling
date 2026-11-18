# So sánh kết quả QM9 tải từ Modal ngày 18/11/2026

Đã tải 26 file từ volume `sampling-data`: baseline ở `/outputs/modal`, ReMDM/Two-Temperatures ở `/outputs/new-seed0`, và ba phương pháp diversity ở `/outputs/diversity-seed0`.

Mỗi phương pháp có **6.695 đầu ra**, cùng các example theo cùng thứ tự. Pass95 là valid và **QED ≥ 0.5614854131280362**. Distinct được đếm theo canonical SMILES. Đã tính lại từ JSONL và đối chiếu với metrics trong log; các số đếm đều khớp.

## Toàn bộ đầu ra

| Phương pháp | Valid (%) | Pass95 (%) | Pass95 count | Unique valid | Distinct valid + pass95 | NFE/mẫu | Tổng model NFE | Thời gian sinh (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 58.54 | 3.21 | 215 | 3,466 | 213 | 32.00 | 214,240 | — |
| BoN | 74.41 | 39.45 | 2,641 | 4,508 | 2,390 | 512.00 | 3,427,840 | — |
| VGR | 88.59 | 25.06 | 1,678 | 5,635 | 1,509 | 32.00 | 214,240 | — |
| VGB | 80.15 | 63.82 | 4,273 | 4,381 | 3,333 | 501.99 | 3,360,798 | — |
| VGB-Momentum | 93.50 | 88.05 | 5,895 | 4,351 | 3,993 | 301.19 | 2,016,442 | — |
| ReMDM | 83.60 | 49.54 | 3,317 | 5,071 | 2,929 | 512.00 | 3,427,840 | 680.5 |
| Two-Temperatures | 94.38 | 58.64 | 3,926 | 4,873 | 2,783 | 512.00 | 3,427,840 | 710.5 |
| Temperature | 50.02 | 2.46 | 165 | 3,009 | 164 | 32.00 | 214,240 | 41.2 |
| VGR-SWR | 49.38 | 0.03 | 2 | 1,616 | 2 | 32.00 | 214,240 | 2,237.4 |
| BoN-MMR | 100.00 | 40.36 | 2,702 | 6,272 | 2,504 | 512.00 | 3,427,840 | 670.1 |

Các phương pháp có cùng số đầu ra nhưng dùng lượng compute khác nhau. Thời gian và số lượt verifier của run cũ không được ghi trong metrics, nên để trống thay vì suy ra từ thời lượng app.

## Cùng ngân sách model NFE được log

Ngân sách chung cho cả 10 phương pháp: **214,240 model NFE**. Lấy prefix đầu ra theo thứ tự đã lưu, tính đủ mọi proposal và không bỏ qua đầu ra invalid/đắt. Dừng trước đầu ra tiếp theo nếu vượt ngân sách.

| Phương pháp | NFE đã dùng | Đầu ra hoàn tất | Pass95 count | Distinct valid + pass95 |
|---|---:|---:|---:|---:|
| Base | 214,240 | 6,695 | 215 | 213 |
| BoN | 214,016 | 418 | 173 | 172 |
| VGR | 214,240 | 6,695 | 1,678 | 1,509 |
| VGB | 214,054 | 426 | 277 | 273 |
| VGB-Momentum | 214,185 | 707 | 628 | 588 |
| ReMDM | 214,016 | 418 | 189 | 189 |
| Two-Temperatures | 214,016 | 418 | 244 | 242 |
| Temperature | 214,240 | 6,695 | 165 | 164 |
| VGR-SWR | 214,240 | 6,695 | 2 | 2 |
| BoN-MMR | 214,016 | 418 | 175 | 173 |

Với nhóm dùng trên 32 NFE/mẫu, có thể so sánh thêm tại **2,016,442 model NFE**. Base, VGR, Temperature và VGR-SWR không có đủ đầu ra để phủ ngân sách này nên không ngoại suy.

| Phương pháp | NFE đã dùng | Đầu ra hoàn tất | Distinct valid + pass95 |
|---|---:|---:|---:|
| BoN | 2,016,256 | 3,938 | 1,456 |
| VGB | 2,016,216 | 4,024 | 2,198 |
| VGB-Momentum | 2,016,442 | 6,695 | 3,993 |
| ReMDM | 2,016,256 | 3,938 | 1,789 |
| Two-Temperatures | 2,016,256 | 3,938 | 1,858 |
| BoN-MMR | 2,016,256 | 3,938 | 1,522 |

NFE ở đây chưa tính chi phí verifier và không phải cùng GPU-time/FLOPs. NFE của Base/BoN cũ được ghi theo số bước lịch, còn các phương pháp mới đếm model calls thực tế và cache. Prefix này không tái dựng thời điểm hoàn tất đầu ra khi chạy batch.

## Chênh lệch so với baseline tại cùng tổng model NFE được log

| Phương pháp mới | Baseline | Thay đổi distinct pass95 | Thay đổi (%) |
|---|---|---:|---:|
| Temperature | Base | -49 | -23.00 |
| VGR-SWR | VGR | -1,507 | -99.87 |
| BoN-MMR | BoN | +114 | +4.77 |
| ReMDM | BoN | +539 | +22.55 |
| Two-Temperatures | BoN | +393 | +16.44 |

VGB-Momentum có số distinct pass95 cao nhất trên toàn bộ đầu ra. Trong nhóm BoN/ReMDM/Two-Temperatures/BoN-MMR cùng 3.427.840 NFE, ReMDM đạt số distinct pass95 cao nhất. Two-Temperatures có pass95 cao hơn ReMDM nhưng nhiều phân tử trùng hơn.

BoN-MMR tăng 114 distinct pass95 so với BoN (+4,77%); archive có 2.504 phân tử và 198 lần chọn lại phân tử đã có. Valid 100% một phần đến từ quy tắc ưu tiên candidate valid khi pool chưa có pass95; BoN cũ chọn theo binary reward nên không có ưu tiên này.

Temperature T=1,25 giảm distinct pass95 so với Base trong run này. VGR-SWR loại được candidate trùng trong từng bước nhưng chỉ đạt 2 distinct pass95, nên cấu hình hiện tại không cải thiện mục tiêu phân tử distinct có reward cao. Việc không trùng candidate không bảo đảm diversity của phân tử cuối cùng.

## Cấu hình và phạm vi diễn giải

| Phương pháp mới | Cấu hình ghi trong metrics | Verifier evaluations |
|---|---|---:|
| ReMDM | `{"N": 16, "batch_size": 256, "confidence": false, "eta": 0.1, "schedule": "rescale", "steps": 32, "switch_time": 1.0, "temperature": 1.0}` | 0 |
| Two-Temperatures | `{"N": 16, "batch_size": 256, "mode": "tlc", "position_temperature": 1.0, "steps": 32, "threshold": 0.6, "token_temperature": 1.0}` | 0 |
| Temperature | `{"N": 1, "batch_size": 256, "steps": 32, "temperature": 1.25}` | 0 |
| VGR-SWR | `{"K": 8, "L_f": 8, "algorithm": "VGR-SWR", "candidate_sampling": "gumbel_top_k", "forward_selection": "random", "length": 32, "temperature": 1.0}` | 6,075,674 |
| BoN-MMR | `{"N": 16, "archive_size": 2048, "batch_size": 256, "fingerprint_bits": 2048, "fingerprint_radius": 2, "mmr_lambda": 0.5, "steps": 32, "temperature": 1.0}` | 0 |

Các run mới dùng seed 0; seed của baseline cũ không được ghi. Đây là các lượt chạy độc lập, chưa có trung bình nhiều seed hay khoảng tin cậy. Các đường sinh native mới còn có kiểm tra trạng thái chưa hoàn tất; baseline cũ có trước thay đổi đó. Không chạy thêm inference/GPU để tạo bảng này.

## File

- `comparison.csv` / `comparison.json`: bảng đầy đủ và dữ liệu tổng hợp.
- `common_budget.csv`: cả 10 phương pháp ở ngân sách model NFE chung.
- `higher_cost_budget.csv`: nhóm chi phí cao ở ngân sách lớn hơn.
- `paired_deltas.csv`: chênh lệch so với baseline tương ứng.
- `metrics.json`: metrics gốc đọc từ log hoàn tất.
- `validation.json`: kết quả đối chiếu số đếm và thứ tự example.
- `download_manifest.json`: nguồn, kích thước, mtime và SHA-256 của từng file.
- `raw/`: JSONL, log, metrics và archive tải từ Modal.
- `build_report.py`: tạo lại bảng bằng Python standard library.
