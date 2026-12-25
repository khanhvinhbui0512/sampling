"""Submit a bounded feedback-checkpoint evaluation on a selected Modal workspace."""

import argparse
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import modal

from dispatch_capped_continuation import check_budget, gpu_cost, modal_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--mode", choices=("smoke", "evaluate"), required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dispatch-record", type=Path, required=True)
    parser.add_argument("--verifier-path", default="outputs/text/paper-vgb/verifier_train.json")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=1)
    parser.add_argument("--momentum-only", action="store_true",
                        help="Evaluate only VGB-Momentum on the feedback checkpoint")
    parser.add_argument("--baseline", action="append", default=[], metavar="SAMPLER:SEED",
                        help="Run a TLC or ReMDM-Loop seed on the feedback checkpoint, repeatable")
    parser.add_argument("--timeout-minutes", type=int)
    parser.add_argument("--margin-minutes", type=int, default=60)
    parser.add_argument("--billing-start", type=date.fromisoformat)
    args = parser.parse_args()
    if not 1 <= args.seed_count <= 2 or not 0 <= args.first_seed <= 8 - args.seed_count:
        parser.error("Submit one or two seeds in the 0..7 range")
    smoke = args.mode == "smoke"
    max_minutes = 60 if smoke else 300
    timeout_minutes = max_minutes if args.timeout_minutes is None else args.timeout_minutes
    if not 1 <= timeout_minutes <= max_minutes:
        parser.error(f"Timeout must be 1..{max_minutes} minutes")
    if args.margin_minutes < 0:
        parser.error("GPU margin must be nonnegative")
    today = datetime.now(timezone.utc).date()
    billing_start = args.billing_start or today.replace(day=1)
    if billing_start > today:
        parser.error("Billing start cannot be in the future")
    if smoke and (args.first_seed, args.seed_count) != (0, 1):
        parser.error("The eight-question smoke uses seed 0")
    if smoke and args.momentum_only:
        parser.error("--momentum-only requires --mode evaluate")
    if args.baseline and (smoke or args.momentum_only or (args.first_seed, args.seed_count) != (0, 1)):
        parser.error("Use baseline sampler and seed pairs with --mode evaluate by themselves")
    for value in (args.output_dir, args.verifier_path):
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            parser.error("Volume paths must be relative")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.text_generation.paper_feedback import (
        FEEDBACK_ARMS, FEEDBACK_BASELINES, FEEDBACK_MOMENTUM, load_paper_manifest,
    )

    training = load_paper_manifest(args.training_manifest)
    baseline_tasks = []
    for value in args.baseline:
        try:
            sampler, seed = value.split(":", 1)
            task = (f"Feedback-{sampler}", int(seed))
        except ValueError:
            parser.error("Baseline tasks use TLC:SEED or ReMDM-Loop:SEED")
        if task[0] not in FEEDBACK_BASELINES or not 0 <= task[1] < 8 or task in baseline_tasks:
            parser.error("Baseline tasks must be distinct TLC or ReMDM-Loop seeds within 0..7")
        baseline_tasks.append(task)
    if args.dispatch_record.exists():
        raise SystemExit(f"Already submitted: {args.dispatch_record}")
    current = subprocess.check_output([sys.executable, "-m", "modal", "profile", "current"], text=True).strip()
    if current != args.profile:
        raise SystemExit(f"Set MODAL_PROFILE={args.profile} before dispatch")
    apps = modal_json(args.profile, "app", "list", "--json")
    if any(int(app["tasks"]) for app in apps):
        raise SystemExit("Workspace has an active task")
    usage = modal_json(args.profile, "billing", "report", "--for", "today", "--resolution", "h",
                       "--show-resources", "--json")
    if billing_start < today:
        usage += modal_json(args.profile, "billing", "report", "--start", billing_start.isoformat(),
                            "--end", today.isoformat(), "--show-resources", "--json")
    rate = float(modal_json(args.profile, "billing", "rates", "--json")["gpu_hour_cost_rtx6000"])
    spent = gpu_cost(usage)
    timeout_hours = timeout_minutes / 60
    projected = check_budget(spent, rate, execution_hours=timeout_hours,
                             margin_hours=args.margin_minutes / 60)
    args.dispatch_record.parent.mkdir(parents=True, exist_ok=True)
    app = "sampling-paper-vgb"
    worker = modal.Function.from_name(app, "feedback_smoke" if smoke else "feedback_evaluate")
    if timeout_minutes != max_minutes:
        worker = worker.with_options(timeout=timeout_minutes * 60)
    worker_args = (training, args.output_dir)
    if not smoke:
        worker_args += (args.first_seed, args.seed_count)
    worker_options = {"verifier_path": args.verifier_path}
    if args.momentum_only:
        worker_options["momentum_only"] = True
    if baseline_tasks:
        worker_options["baseline_tasks"] = baseline_tasks
    call = worker.spawn(*worker_args, **worker_options)
    arms = (FEEDBACK_MOMENTUM,) if args.momentum_only else FEEDBACK_ARMS
    tasks = baseline_tasks or [(arm, seed) for seed in range(args.first_seed, args.first_seed + args.seed_count)
                               for arm in arms]
    record = {
        "app": app, "profile": args.profile, "call_id": call.object_id, "mode": args.mode,
        "seeds": sorted({seed for _, seed in tasks}),
        "arms": list(dict.fromkeys(arm for arm, _ in tasks)), "tasks": tasks,
        "questions": 8 if smoke else 300, "output_dir": args.output_dir,
        "training": training, "verifier_path": args.verifier_path, "timeout_hours": timeout_hours,
        "gpu_margin_minutes": args.margin_minutes,
        "billing_start_utc": billing_start.isoformat(),
        "gpu_spent_before_usd": spent, "gpu_hour_rate_usd": rate,
        "gpu_budget_estimate_with_margin_usd": projected,
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.dispatch_record.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Submitted {training['method']} call {call.object_id}. GPU estimate including margin: ${projected:.2f}")


if __name__ == "__main__":
    main()
