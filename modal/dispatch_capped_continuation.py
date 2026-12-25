"""Submit a non-overlapping two-seed GSM8K slice within a $30 GPU/workspace cap."""

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal


APP_NAME = "sampling-paper-two-temperatures"
GPU_LIMIT_USD = 30.0


def modal_json(profile, *args):
    return json.loads(subprocess.check_output(
        [sys.executable, "-m", "modal", *args, "--profile", profile], text=True
    ))


def gpu_cost(rows):
    names = ("RTX", "A100", "A10", "H100", "H200", "B200", "B300", "L4", "L40", "T4")
    return sum(float(row["cost"]) for row in rows
               if str(row.get("resource", "")).upper().startswith(names))


def check_budget(spent, hourly_rate, *, execution_hours=7, margin_hours=1):
    projected = float(spent) + (execution_hours + margin_hours) * float(hourly_rate)
    if projected > GPU_LIMIT_USD:
        raise ValueError(f"GPU budget: ${spent:.2f} spent + "
                         f"{execution_hours + margin_hours} h × ${hourly_rate:.2f}/h "
                         f"= ${projected:.2f} > ${GPU_LIMIT_USD:.2f}")
    return projected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--first-seed", required=True, type=int)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest-dir", default="reports/modal-text-2026-11-28")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.profile):
        parser.error("invalid profile")
    if args.first_seed < 0 or args.first_seed + 2 > 64:
        parser.error("two seeds must fit in 0..63")
    output = Path(args.output_dir)
    if output.is_absolute() or ".." in output.parts or not output.parts:
        parser.error("output-dir must be a relative volume path")
    manifest_dir = Path(args.manifest_dir)
    if manifest_dir.is_absolute() or ".." in manifest_dir.parts or not manifest_dir.parts:
        parser.error("manifest-dir must be a relative local path")
    current = subprocess.check_output([sys.executable, "-m", "modal", "profile", "current"], text=True).strip()
    if current != args.profile:
        raise SystemExit(f"Activate {args.profile} before dispatch; current profile is {current}")
    manifest = manifest_dir / (
        f"capped-{args.profile}-seeds-{args.first_seed:02d}-{args.first_seed + 1:02d}-dispatch.json"
    )
    if manifest.exists():
        raise SystemExit(f"Already submitted; inspect {manifest} instead of dispatching twice")
    apps = modal_json(args.profile, "app", "list", "--json")
    active = [item for item in apps if int(item.get("tasks", "0")) > 0]
    if active:
        raise SystemExit(f"Workspace has active tasks; cannot reserve a reliable GPU budget: {active}")
    rates = modal_json(args.profile, "billing", "rates", "--json")
    usage = modal_json(args.profile, "billing", "report", "--for", "this month", "--show-resources", "--json")
    spent = gpu_cost(usage)
    hourly_rate = float(rates["gpu_hour_cost_rtx6000"])
    projected = check_budget(spent, hourly_rate)
    call = modal.Function.from_name(APP_NAME, "run_capped_comparison").spawn(
        args.output_dir, 300, 2, 8, args.first_seed
    )
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "profile": args.profile, "app": APP_NAME, "call_id": call.object_id,
        "output_dir": args.output_dir, "questions": 300,
        "seeds": [args.first_seed, args.first_seed + 1],
        "methods": ["Base", "TLC", "ReMDM-Loop"],
        "gpu_spent_before_usd": spent,
        "gpu_hour_rate_usd": hourly_rate,
        "gpu_ceiling_with_margin_usd": projected,
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n")
    print(f"Submitted call {call.object_id}; seeds {args.first_seed}-{args.first_seed + 1}")
    print(f"GPU spent before ${spent:.2f}; seven-hour job plus one-hour margin ${projected:.2f}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
