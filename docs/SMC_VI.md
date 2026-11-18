# SMC trong nhánh của Vinh

SMC là một lựa chọn mới của runner `src/qm9/inference.py`, chạy cùng model,
verifier, scorer và định dạng JSONL của các method hiện có. Đọc
`src/algorithms/smc.py` để theo vòng lặp; cấu hình được kiểm tra trong
`src/algorithms/config.py`. Các sampler gốc được giữ nguyên.

## Luồng lấy mẫu

Một population mặc định có tám hạt. Các slot QM9 cùng prompt, trạng thái
ban đầu và hàm reward được xếp chung nhóm qua `task.smc_context_key`.
Nhóm cuối dùng số slot còn lại; `--count 1` vì thế chỉ tạo một hạt.

Mỗi bước dùng posterior MDLM gốc trong `src/qm9/harness.py`. Verifier đánh
giá trạng thái còn MASK; trạng thái hoàn chỉnh dùng reward chính xác.
Với `G = max(value, value_floor)`, trọng số được cập nhật bằng
`logw += log(G_new) - log(G_old)`. Khi ESS thấp hơn tỷ lệ cấu hình nhân số
hạt, thuật toán lấy mẫu lại trong population đó và đặt lại trọng số.
Token đã cố định được giữ nguyên. Đầu ra còn MASK sau giới hạn bước được
ghi là thất bại với output rỗng.

Mặc định trả các hạt cuối trước khi resampling terminal, để đo coverage.
`--smc-terminal-resample` bật bước resampling cuối để khảo sát lựa chọn
theo trọng số. Cả hai là thí nghiệm hữu hạn hạt; code không khẳng định đầu
ra không trọng số là mẫu chính xác từ phân phối reward đích.

Đây là SMC trên lịch MDLM của nhánh Vinh. Sampler SMC trong nghiên cứu cũ
mở ngẫu nhiên từng vị trí, nên các kết quả cũ không mô tả lần triển khai này.
SMC hiện là baseline riêng; VGB, Momentum, ReMDM và các method khác vẫn
giữ thuật toán của chúng.

## Chạy trên CECS

Trong `~/data/sampling`, config `config-cecs/qm9_inference.yaml` kế thừa
cấu hình 25k của Vinh và đổi đường dẫn tới các tài sản CECS đã có trong
`../MDM-VGB`. Các trọng số này thuộc nghiên cứu CECS trước đây, chưa được
đồng nhất với checkpoint của các kết quả Modal lưu trong repo.

Trong một allocation GPU của Slurm:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
~/data/envs/mdmvgb/bin/python src/qm9/inference.py \
  --config config-cecs/qm9_inference.yaml --algorithm SMC \
  --particles 8 --smc-ess-threshold 0.5 --steps 32 --seed 0 \
  --count 128 --output outputs/smc/seed0/smc.jsonl
```

Smoke nhỏ Base/VGR/SMC được chuẩn bị bằng `jobs/cecs_smc_smoke.sbatch`:
một GPU, bốn CPU, 24 GiB RAM và giới hạn năm phút. Job ghi từng lệnh, mã
thoát, thời gian thực và JSONL vào thư mục mang mã job. Chỉ submit khi
Slurm controller hoạt động và tổng tài nguyên tài khoản nằm trong giới hạn.

Thêm `--token-temperature 0.8` để thử SMC với nhiệt độ token khác.
`--particles` là số hạt; `--N` vẫn mang nghĩa riêng của các method gốc.
Để kiểm tra CPU bằng các mô hình toy:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
  ~/data/envs/mdmvgb/bin/python -m unittest discover -s tests -v
```

## Cách đọc chi phí và kết quả

Runner trả một dòng cho mỗi slot yêu cầu. Cả population chỉ hoàn thành sau
khi đã tính xong các hạt của nó. Vì vậy dòng đầu tiên của nhóm nhận toàn bộ
`stats.nfe` và `stats.verifier_nfe` đã dùng cho nhóm; các dòng sau nhận 0.
Đây là cách phân bổ chi phí chung, không phải những dòng sau được sinh miễn phí.
Ứng viên bị bỏ khi resampling vẫn được tính chi phí.

`src/qm9/compare_results.py` tiếp tục so sánh prefix đầu ra theo model NFE,
đúng quy ước hiện tại của nhánh. Các giá trị `verifier_evaluations` trong
metrics và `verifier_nfe` trong stats được báo riêng. Chưa thể gọi đây là
so sánh tổng chi phí model + verifier trên mọi baseline, hoặc so sánh cùng
thời gian GPU. Khi dùng các file kết quả, giữ cùng checkpoint, seed và
cấu hình scorer trong một phép so sánh.

`smc_group`, `smc_ancestor`, `smc_ess_trace` và `smc_resampling_events`
giúp kiểm tra population. Bảng báo cáo cũ tiếp tục gắn với những lượt chạy
cũ; test toy hoặc smoke mới không phải một kết quả QM9 nhiều seed.
