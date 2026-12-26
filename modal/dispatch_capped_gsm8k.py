"""Submit one bounded GSM8K comparison after checking a workspace's GPU usage."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import modal


PROFILE = "khanhvinhbuilhp"
APP_NAME = "sampling-paper-two-temperatures"
OUTPUT_DIR = "outputs/text/shared-gsm8k-300x2-khanhvinhbuilhp-2026-11-27"
MANIFEST = Path("reports/modal-text-2026-11-27/capped-khanhvinhbuilhp-dispatch.json")


def modal_json(*args):
    return json.loads(subprocess.check_output(
        ["python", "-m", "modal", *args, "--profile", PROFILE], text=True
    ))


def main():
    active = subprocess.check_output(
        ["python", "-m", "modal", "profile", "current"], text=True
    ).strip()
    if active != PROFILE:
        raise SystemExit(f"Activate {PROFILE} before dispatch; current profile is {active}")
    if MANIFEST.exists():
        raise SystemExit(f"Already submitted; inspect {MANIFEST} instead of dispatching twice")

    rates = modal_json("billing", "rates", "--json")
    usage = modal_json("billing", "report", "--for", "this month", "--show-resources", "--json")
    gpu_spent = sum(
        float(row["cost"]) for row in usage
        if row.get("resource", "").upper().startswith(("RTX", "A100", "A10", "H100", "H200", "B200", "B300", "L4", "L40", "T4"))
    )
    gpu_hour = float(rates["gpu_hour_cost_rtx6000"])
    # The function's seven-hour timeout plus one hour of startup/idle margin.
    upper_estimate = gpu_spent + 8 * gpu_hour
    if upper_estimate > 30:
        raise SystemExit(
            f"GPU budget check failed: ${gpu_spent:.2f} spent + "
            f"8 h × ${gpu_hour:.2f}/h = ${upper_estimate:.2f} > $30"
        )

    call = modal.Function.from_name(APP_NAME, "run_capped_comparison").spawn(
        OUTPUT_DIR, 300, 2, 8
    )
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "profile": PROFILE,
        "app": APP_NAME,
        "call_id": call.object_id,
        "output_dir": OUTPUT_DIR,
        "questions": 300,
        "samples_per_method": 2,
        "methods": ["Base", "TLC", "ReMDM-Loop"],
        "gpu_spent_before_usd": gpu_spent,
        "gpu_hour_rate_usd": gpu_hour,
        "gpu_ceiling_with_one_hour_margin_usd": upper_estimate,
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n")
    print(f"Submitted one seven-hour-capped GPU call: {call.object_id}")
    print(f"GPU spend before: ${gpu_spent:.2f}; estimate including margin: ${upper_estimate:.2f}")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
