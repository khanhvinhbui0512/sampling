"""Rebuild the QM9 comparison from the downloaded JSONL and metric logs (stdlib only)."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
THRESHOLD = 0.5614854131280362
CASES = [
    ("Base", "modal", "base"),
    ("BoN", "modal", "bon"),
    ("VGR", "modal", "vgr"),
    ("VGB", "modal", "vgb"),
    ("VGB-Momentum", "modal", "vgb_momentum"),
    ("ReMDM", "new-seed0", "remdm"),
    ("Two-Temperatures", "new-seed0", "two_temperatures"),
    ("Temperature", "diversity-seed0", "temperature"),
    ("VGR-SWR", "diversity-seed0", "vgr_swr"),
    ("BoN-MMR", "diversity-seed0", "bon_mmr"),
]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prefix(records, budget):
    cost = samples = valid = passed = 0
    distinct = set()
    for nfe, is_valid, canonical in records:
        if cost + nfe > budget:
            break
        cost += nfe
        samples += 1
        valid += int(is_valid)
        passed += int(canonical is not None)
        if canonical is not None:
            distinct.add(canonical)
    return {"used_model_nfe": cost, "num_outputs": samples, "valid": valid,
            "pass95_count": passed, "unique_valid_pass95": len(distinct)}


def main():
    summaries, metrics_by_method, records_by_method = [], {}, {}
    input_hashes, validations = {}, []
    for method, directory, slug in CASES:
        source = ROOT / "raw" / directory
        log = (source / f"{slug}.log").read_text()
        metric_lines = [line.split("metrics ", 1)[1] for line in log.splitlines()
                        if " | INFO | metrics {" in line]
        assert len(metric_lines) == 1, (method, "missing/ambiguous completion metrics")
        metrics = json.loads(metric_lines[0])
        metric_file = source / f"{slug}.metrics.json"
        if metric_file.exists():
            assert metrics == json.loads(metric_file.read_text()), method
        assert metrics["reward_threshold"] == THRESHOLD, method
        rows = [json.loads(line) for line in (source / f"{slug}.jsonl").read_text().splitlines()
                if line.strip()]
        examples = hashlib.sha256()
        records = []
        unique_valid = set()
        candidate_failures = 0
        for row in rows:
            examples.update(json.dumps(row["example"], sort_keys=True).encode() + b"\n")
            canonical = row["canonical_smiles"]
            valid = bool(canonical and float(row["qed"]) > 0)
            passed = valid and float(row["qed"]) >= THRESHOLD
            assert bool(row["valid"]) == valid, method
            assert bool(row["pass95"]) == passed, method
            nfe = float(row["stats"]["nfe"])
            assert math.isfinite(nfe) and nfe >= 0, method
            records.append((nfe, valid, canonical if passed else None))
            if valid:
                unique_valid.add(canonical)
            candidate_failures += int(row["stats"].get("candidate_budget_failures", 0))
        full = prefix(records, math.inf)
        assert full["num_outputs"] == metrics["num_samples"] == 6695, method
        assert full["valid"] == metrics["valid"], method
        assert len(unique_valid) == metrics["unique_valid"], method
        assert full["unique_valid_pass95"] == metrics["unique_valid_pass95"], method
        assert math.isclose(full["pass95_count"] / len(rows), metrics["pass95"]), method
        assert math.isclose(full["valid"] / len(rows), metrics["valid_ratio"]), method
        assert math.isclose(full["used_model_nfe"] / len(rows), metrics["nfe_mean"]), method
        if "total_model_nfe" in metrics:
            assert full["used_model_nfe"] == metrics["total_model_nfe"], method
        if method == "BoN-MMR":
            archive = json.loads((source / "bon_mmr.archive.json").read_text())["canonical_smiles"]
            assert set(archive) == {canonical for _, _, canonical in records if canonical is not None}
            assert len(archive) == metrics["archive_unique_size"]
            assert full["pass95_count"] - len(archive) == metrics["archive_duplicates_selected"]
        if method == "VGR-SWR":
            assert sum(row["stats"].get("candidate_duplicates", 0) for row in rows) == metrics["candidate_duplicates"] == 0
            assert sum(row["stats"]["candidate_proposals"] for row in rows) == metrics["candidate_proposals"]
        config = metrics.get("sampler_config", {})
        summary = {"method": method, "group": "old" if directory == "modal" else "new",
                   "num_outputs": len(rows), "seed": metrics.get("seed"),
                   "valid": full["valid"], "valid_pct": metrics["valid_ratio"] * 100,
                   "pass95_count": full["pass95_count"], "pass95_pct": metrics["pass95"] * 100,
                   "unique_valid": len(unique_valid), "unique_valid_pass95": full["unique_valid_pass95"],
                   "unique_fraction_of_pass95_pct": full["unique_valid_pass95"] / full["pass95_count"] * 100,
                   "pass95_duplicates": full["pass95_count"] - full["unique_valid_pass95"],
                   "model_nfe_per_output": full["used_model_nfe"] / len(rows),
                   "total_model_nfe": full["used_model_nfe"],
                   "sampling_seconds": metrics.get("sampling_seconds"),
                   "verifier_evaluations": metrics.get("verifier_evaluations"),
                   "candidate_budget_failures": candidate_failures if directory != "modal" else None,
                   "sampler_config": config, "source_jsonl": f"raw/{directory}/{slug}.jsonl"}
        summaries.append(summary)
        metrics_by_method[method] = metrics
        records_by_method[method] = records
        input_hashes[method] = examples.hexdigest()
        validations.append({"method": method, "completed_metrics_in_log": True,
                            "jsonl_counts_match_metrics": True, "outputs": len(rows)})
    assert len(set(input_hashes.values())) == 1, "Input examples/order differ across methods"

    minimum_budget = min(row["total_model_nfe"] for row in summaries)
    fixed = [{"method": row["method"], "budget_model_nfe": minimum_budget,
              **prefix(records_by_method[row["method"]], minimum_budget)} for row in summaries]
    high_cost_methods = [row["method"] for row in summaries if row["model_nfe_per_output"] > 32]
    high_budget = min(row["total_model_nfe"] for row in summaries if row["method"] in high_cost_methods)
    high_cost = [{"method": name, "budget_model_nfe": high_budget,
                  **prefix(records_by_method[name], high_budget)} for name in high_cost_methods]
    old_reference = {row["method"]: row for row in summaries}
    deltas = []
    for new, old in [("Temperature", "Base"), ("VGR-SWR", "VGR"), ("BoN-MMR", "BoN"),
                     ("ReMDM", "BoN"), ("Two-Temperatures", "BoN")]:
        current, baseline = old_reference[new], old_reference[old]
        deltas.append({"method": new, "reference": old,
                       "unique_valid_pass95_delta": current["unique_valid_pass95"] - baseline["unique_valid_pass95"],
                       "unique_valid_pass95_relative_pct": (current["unique_valid_pass95"] / baseline["unique_valid_pass95"] - 1) * 100,
                       "same_logged_model_nfe": current["total_model_nfe"] == baseline["total_model_nfe"]})
    report = {"reward_threshold": THRESHOLD, "num_outputs_per_method": 6695,
              "input_examples_sha256": next(iter(input_hashes.values())),
              "cost_scope": "Logged per-output model NFE, including discarded proposals; excludes verifier cost and does not reconstruct wall-clock output availability. Older Base/BoN logs used scheduled steps rather than explicit model-call counters.",
              "limitations": ["The old run's seed was not recorded; new runs use seed 0. No repeated seeds or confidence intervals.",
                              "The newer native sampler blanks incomplete states and counts cache reuse explicitly; the old baseline predates these changes.",
                              "No new inference or GPU jobs were launched to produce this report."],
              "full_runs": summaries, "common_budget": fixed,
              "higher_cost_group_budget": high_cost, "paired_deltas": deltas}
    (ROOT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "metrics.json").write_text(json.dumps(metrics_by_method, indent=2) + "\n")
    (ROOT / "validation.json").write_text(json.dumps({"all_checks_passed": True, "same_input_examples_and_order": True,
                                                     "methods": validations}, indent=2) + "\n")
    csv_rows = [{**row, "sampler_config": json.dumps(row["sampler_config"], sort_keys=True)} for row in summaries]
    write_csv(ROOT / "comparison.csv", csv_rows)
    write_csv(ROOT / "common_budget.csv", fixed)
    write_csv(ROOT / "higher_cost_budget.csv", high_cost)
    write_csv(ROOT / "paired_deltas.csv", deltas)

    lines = ["# So sánh kết quả QM9 tải từ Modal ngày 18/11/2026", "",
             "Đã tải 26 file từ volume `sampling-data`: baseline ở `/outputs/modal`, ReMDM/Two-Temperatures ở `/outputs/new-seed0`, và ba phương pháp diversity ở `/outputs/diversity-seed0`.", "",
             "Mỗi phương pháp có **6.695 đầu ra**, cùng các example theo cùng thứ tự. Pass95 là valid và **QED ≥ 0.5614854131280362**. Distinct được đếm theo canonical SMILES. Đã tính lại từ JSONL và đối chiếu với metrics trong log; các số đếm đều khớp.", "",
             "## Toàn bộ đầu ra", "",
             "| Phương pháp | Valid (%) | Pass95 (%) | Pass95 count | Unique valid | Distinct valid + pass95 | NFE/mẫu | Tổng model NFE | Thời gian sinh (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        duration = f"{row['sampling_seconds']:,.1f}" if row["sampling_seconds"] is not None else "—"
        lines.append(f"| {row['method']} | {row['valid_pct']:.2f} | {row['pass95_pct']:.2f} | {row['pass95_count']:,} | {row['unique_valid']:,} | {row['unique_valid_pass95']:,} | {row['model_nfe_per_output']:.2f} | {row['total_model_nfe']:,.0f} | {duration} |")
    lines += ["", "Các phương pháp có cùng số đầu ra nhưng dùng lượng compute khác nhau. Thời gian và số lượt verifier của run cũ không được ghi trong metrics, nên để trống thay vì suy ra từ thời lượng app.", "",
              "## Cùng ngân sách model NFE được log", "",
              f"Ngân sách chung cho cả 10 phương pháp: **{minimum_budget:,.0f} model NFE**. Lấy prefix đầu ra theo thứ tự đã lưu, tính đủ mọi proposal và không bỏ qua đầu ra invalid/đắt. Dừng trước đầu ra tiếp theo nếu vượt ngân sách.", "",
              "| Phương pháp | NFE đã dùng | Đầu ra hoàn tất | Pass95 count | Distinct valid + pass95 |",
              "|---|---:|---:|---:|---:|"]
    for row in fixed:
        lines.append(f"| {row['method']} | {row['used_model_nfe']:,.0f} | {row['num_outputs']:,} | {row['pass95_count']:,} | {row['unique_valid_pass95']:,} |")
    lines += ["", f"Với nhóm dùng trên 32 NFE/mẫu, có thể so sánh thêm tại **{high_budget:,.0f} model NFE**. Base, VGR, Temperature và VGR-SWR không có đủ đầu ra để phủ ngân sách này nên không ngoại suy.", "",
              "| Phương pháp | NFE đã dùng | Đầu ra hoàn tất | Distinct valid + pass95 |",
              "|---|---:|---:|---:|"]
    for row in high_cost:
        lines.append(f"| {row['method']} | {row['used_model_nfe']:,.0f} | {row['num_outputs']:,} | {row['unique_valid_pass95']:,} |")
    lines += ["", "NFE ở đây chưa tính chi phí verifier và không phải cùng GPU-time/FLOPs. NFE của Base/BoN cũ được ghi theo số bước lịch, còn các phương pháp mới đếm model calls thực tế và cache. Prefix này không tái dựng thời điểm hoàn tất đầu ra khi chạy batch.", "",
              "## Chênh lệch so với baseline tại cùng tổng model NFE được log", "",
              "| Phương pháp mới | Baseline | Thay đổi distinct pass95 | Thay đổi (%) |",
              "|---|---|---:|---:|"]
    for row in deltas:
        lines.append(f"| {row['method']} | {row['reference']} | {row['unique_valid_pass95_delta']:+,} | {row['unique_valid_pass95_relative_pct']:+.2f} |")
    lines += ["", "VGB-Momentum có số distinct pass95 cao nhất trên toàn bộ đầu ra. Trong nhóm BoN/ReMDM/Two-Temperatures/BoN-MMR cùng 3.427.840 NFE, ReMDM đạt số distinct pass95 cao nhất. Two-Temperatures có pass95 cao hơn ReMDM nhưng nhiều phân tử trùng hơn.", "",
              "BoN-MMR tăng 114 distinct pass95 so với BoN (+4,77%); archive có 2.504 phân tử và 198 lần chọn lại phân tử đã có. Valid 100% một phần đến từ quy tắc ưu tiên candidate valid khi pool chưa có pass95; BoN cũ chọn theo binary reward nên không có ưu tiên này.", "",
              "Temperature T=1,25 giảm distinct pass95 so với Base trong run này. VGR-SWR loại được candidate trùng trong từng bước nhưng chỉ đạt 2 distinct pass95, nên cấu hình hiện tại không cải thiện mục tiêu phân tử distinct có reward cao. Việc không trùng candidate không bảo đảm diversity của phân tử cuối cùng.", "",
              "## Cấu hình và phạm vi diễn giải", "",
              "| Phương pháp mới | Cấu hình ghi trong metrics | Verifier evaluations |",
              "|---|---|---:|"]
    for row in summaries:
        if row["group"] == "new":
            lines.append(f"| {row['method']} | `{json.dumps(row['sampler_config'], sort_keys=True)}` | {row['verifier_evaluations']:,} |")
    lines += ["", "Các run mới dùng seed 0; seed của baseline cũ không được ghi. Đây là các lượt chạy độc lập, chưa có trung bình nhiều seed hay khoảng tin cậy. Các đường sinh native mới còn có kiểm tra trạng thái chưa hoàn tất; baseline cũ có trước thay đổi đó. Không chạy thêm inference/GPU để tạo bảng này.", "",
              "## File", "",
              "- `comparison.csv` / `comparison.json`: bảng đầy đủ và dữ liệu tổng hợp.",
              "- `common_budget.csv`: cả 10 phương pháp ở ngân sách model NFE chung.",
              "- `higher_cost_budget.csv`: nhóm chi phí cao ở ngân sách lớn hơn.",
              "- `paired_deltas.csv`: chênh lệch so với baseline tương ứng.",
              "- `metrics.json`: metrics gốc đọc từ log hoàn tất.",
              "- `validation.json`: kết quả đối chiếu số đếm và thứ tự example.",
              "- `download_manifest.json`: nguồn, kích thước, mtime và SHA-256 của từng file.",
              "- `raw/`: JSONL, log, metrics và archive tải từ Modal.",
              "- `build_report.py`: tạo lại bảng bằng Python standard library.", ""]
    (ROOT / "comparison.md").write_text("\n".join(lines))
    print(json.dumps({"all_checks_passed": True, "full_runs": summaries,
                      "common_budget": fixed, "higher_cost_budget": high_cost, "paired_deltas": deltas}, indent=2))


if __name__ == "__main__":
    main()
