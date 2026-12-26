"""Submit one answer-blind VGB smoke/full job within the $30 GPU cap."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal

from dispatch_capped_continuation import check_budget, gpu_cost


APP = "sampling-paper-vgb"
EXPERIMENT_SEEDS = 8
MAX_SEEDS_PER_JOB = 5


def modal_json(profile, *args):
    return json.loads(subprocess.check_output(
        [sys.executable, "-m", "modal", *args, "--profile", profile], text=True
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--mode", choices=("smoke", "capped"), required=True)
    parser.add_argument("--method", choices=("VGB", "VGB-Momentum", "VGB-Momentum-Constant"),
                        default="VGB")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seed-count", type=int,
                        help="Number of seeds in this slice (default: two for capped, one for smoke)")
    parser.add_argument("--timeout-hours", type=int, help="Maximum GPU function runtime in hours")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--verifier-path", default="outputs/text/paper-vgb/verifier_train.json")
    parser.add_argument("--manifest-dir", default="reports/modal-text-2026-11-29")
    args = parser.parse_args()
    width = args.seed_count if args.seed_count is not None else (1 if args.mode == "smoke" else 2)
    if not 1 <= width <= MAX_SEEDS_PER_JOB or not 0 <= args.first_seed <= EXPERIMENT_SEEDS - width:
        parser.error(f"each slice must use 1..{MAX_SEEDS_PER_JOB} seeds in 0..{EXPERIMENT_SEEDS - 1}")
    if args.mode == "smoke" and width != 1:
        parser.error("smoke mode runs exactly one seed")
    default_timeout = 1 if args.mode == "smoke" else 7
    timeout_hours = args.timeout_hours if args.timeout_hours is not None else default_timeout
    if not 1 <= timeout_hours <= default_timeout:
        parser.error(f"--timeout-hours must be between 1 and {default_timeout}")
    for value in (args.output_dir, args.verifier_path, args.manifest_dir):
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            parser.error("paths must be relative")
    current = subprocess.check_output([sys.executable, "-m", "modal", "profile", "current"], text=True).strip()
    if current != args.profile:
        raise SystemExit(f"Activate {args.profile}; current profile is {current}")
    manifest = Path(args.manifest_dir) / f"{args.method.lower()}-{args.profile}-{args.mode}-seed-{args.first_seed:02d}.json"
    if manifest.exists():
        raise SystemExit(f"Already dispatched: {manifest}")
    apps = modal_json(args.profile, "app", "list", "--json")
    if any(int(app.get("tasks", 0)) for app in apps):
        raise SystemExit("Workspace has an active task; budget cannot be reserved safely")
    usage = modal_json(args.profile, "billing", "report", "--for", "this month", "--show-resources", "--json")
    rates = modal_json(args.profile, "billing", "rates", "--json")
    spent = gpu_cost(usage)
    rate = float(rates["gpu_hour_cost_rtx6000"])
    projected = check_budget(spent, rate, execution_hours=timeout_hours, margin_hours=1)
    method_kwargs = {"method": args.method} if args.method != "VGB" else {}
    function = modal.Function.from_name(APP, "smoke" if args.mode == "smoke" else "run_capped")
    if timeout_hours != default_timeout:
        function = function.with_options(timeout=timeout_hours * 3600)
    if args.mode == "smoke":
        call = function.spawn(
            args.first_seed, 20, 4, args.output_dir, args.verifier_path, **method_kwargs
        )
        questions = 20
    else:
        call = function.spawn(
            args.first_seed, width, 300, 8, args.output_dir, args.verifier_path, **method_kwargs
        )
        questions = 300
    seeds = list(range(args.first_seed, args.first_seed + width))
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "profile": args.profile, "app": APP, "call_id": call.object_id,
        "method": args.method, "mode": args.mode, "seeds": seeds, "questions": questions,
        "output_dir": args.output_dir,
        "verifier_path": None if args.method == "VGB-Momentum-Constant" else args.verifier_path,
        "timeout_hours": timeout_hours,
        "gpu_spent_before_usd": spent, "gpu_hour_rate_usd": rate,
        "gpu_budget_estimate_with_margin_usd": projected,
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n")
    print(f"Submitted {args.mode} {args.method} call {call.object_id} for seeds {seeds}")
    print(f"GPU spent ${spent:.2f}; budget estimate including margin ${projected:.2f}")
    print(manifest)


if __name__ == "__main__":
    main()
