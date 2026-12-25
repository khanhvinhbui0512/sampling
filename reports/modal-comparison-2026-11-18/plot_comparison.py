"""Plot the full-run QM9 comparison as a dependency-free SVG."""

import argparse
import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parent
REQUIRED = {
    "method", "group", "num_outputs", "unique_valid_pass95",
    "valid_pct", "pass95_pct", "model_nfe_per_output",
}
COLORS = {"old": "#2563a6", "new": "#dd6b20"}


def label(value, x, y, *, size=17, color="#24364b", anchor="start", weight=400):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')


def line(x1, y1, x2, y2, *, color="#d9e2eb", width=1):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV has no data rows")
    for row in rows:
        if row["group"] not in COLORS:
            raise ValueError(f"Unexpected group: {row['group']}")
        for field in ("num_outputs", "unique_valid_pass95", "valid_pct",
                      "pass95_pct", "model_nfe_per_output"):
            row[field] = float(row[field])
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"Invalid {field} for {row['method']}")
    outputs = {row["num_outputs"] for row in rows}
    if len(outputs) != 1:
        raise ValueError("Methods have different numbers of outputs")
    return sorted(rows, key=lambda row: row["unique_valid_pass95"], reverse=True)


def plot(rows):
    width = 1620
    row_step = 53
    row_top = 267
    axis_bottom = row_top + row_step * len(rows) - 9
    height = axis_bottom + 156
    panels = [
        (310, 285, 4200, "Distinct Pass95 molecules", [(0, "0"), (2000, "2,000"), (4000, "4,000")]),
        (735, 285, 100, "Valid and Pass95 rates", [(0, "0"), (50, "50"), (100, "100%")]),
        (1155, 285, 512, "Model NFE / output", [(0, "0"), (256, "256"), (512, "512")]),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">QM9 sampling method comparison</title>',
        '<desc id="desc">Bar charts compare distinct Pass95 molecules, Pass95 and valid rates, '
        'and model NFE per output across ten sampling methods.</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
        label("QM9 sampling method comparison", 48, 66, size=32, color="#13283d", weight=700),
        label("Same number of outputs per method  ·  Pass95: valid molecules above a fixed high-QED cutoff",
              48, 105, size=17, color="#52677b"),
        '<rect x="49" y="132" width="15" height="15" rx="3" fill="#2563a6"/>',
        label("Earlier runs", 74, 145, size=16),
        '<rect x="219" y="132" width="15" height="15" rx="3" fill="#dd6b20"/>',
        label("New runs", 244, 145, size=16),
        '<rect x="378" y="137" width="26" height="8" rx="3" fill="#75889b"/>',
        '<circle cx="408" cy="141" r="5" fill="#13283d"/>',
        label("Bar: Pass95 rate; dot: valid rate (rate panel)", 422, 145, size=16),
        label("Method", 48, 210, size=18, color="#13283d", weight=700),
    ]
    for x, span, maximum, title, ticks in panels:
        parts.append(label(title, x, 210, size=18, color="#13283d", weight=700))
        for value, tick in ticks:
            xx = x + span * value / maximum
            parts.append(line(xx, 235, xx, axis_bottom, color="#e2e8ef"))
            parts.append(label(tick, round(xx, 1), axis_bottom + 24, size=14,
                               color="#64778a", anchor="middle"))
    parts.append(line(48, 227, 1567, 227, color="#cfdbe5"))

    for index, row in enumerate(rows):
        cy = row_top + row_step * index
        color = COLORS[row["group"]]
        if index % 2 == 0:
            parts.append(f'<rect x="40" y="{cy - 23}" width="1530" height="46" rx="6" fill="#f7f9fc"/>')
        parts.append(f'<circle cx="55" cy="{cy}" r="5" fill="{color}"/>')
        parts.append(label(row["method"], 72, cy + 6, size=17, color="#1f3449", weight=600))

        count = int(row["unique_valid_pass95"])
        count_width = 285 * count / 4200
        parts.append(f'<rect x="310" y="{cy - 9}" width="{count_width:.2f}" height="18" rx="4" fill="{color}"/>')
        parts.append(label(f"{count:,}", round(310 + count_width + 8, 1), cy + 6,
                           size=15, color="#24364b", weight=600))

        pass_pct = row["pass95_pct"]
        valid_pct = row["valid_pct"]
        pass_width = 285 * pass_pct / 100
        valid_x = 735 + 285 * valid_pct / 100
        parts.append(f'<rect x="735" y="{cy - 9}" width="{pass_width:.2f}" height="18" rx="4" fill="{color}"/>')
        parts.append(f'<circle cx="{valid_x:.2f}" cy="{cy}" r="5.5" fill="#13283d" '
                     'stroke="#ffffff" stroke-width="1.5"/>')
        pass_label = "<0.1%" if pass_pct < 0.1 else f"{pass_pct:.1f}%"
        parts.append(label(pass_label, 1038, cy + 6, size=15,
                           color="#24364b", weight=600))

        nfe = row["model_nfe_per_output"]
        cost_width = 285 * min(nfe, 512) / 512
        parts.append(f'<rect x="1155" y="{cy - 9}" width="{cost_width:.2f}" height="18" rx="4" fill="{color}"/>')
        parts.append(label(f"{nfe:,.1f}", round(1155 + cost_width + 8, 1), cy + 6,
                           size=15, color="#24364b", weight=600))

    footer_y = axis_bottom + 63
    parts.extend([
        line(48, footer_y - 25, 1567, footer_y - 25, color="#cfdbe5"),
        label("Counts and rates use all outputs; computational cost differs by method.",
              48, footer_y, size=16, color="#52677b"),
        label("Logged model NFE excludes verifier cost. Results are from one run per method.",
              48, footer_y + 30, size=16, color="#52677b"),
        label("Source: comparison.csv", 48, footer_y + 61, size=14, color="#71869a"),
        '</g></svg>',
    ])
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=ROOT / "comparison.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "comparison.svg")
    args = parser.parse_args()
    args.output.write_text(plot(read_rows(args.input)), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
