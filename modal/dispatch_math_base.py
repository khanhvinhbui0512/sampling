"""Submit one resumable LLaDA-8B-Base assignment within the GPU cap."""

import argparse
from datetime import date, datetime, timedelta, timezone
import json
from math import floor
import os
from pathlib import Path
import sys
from uuid import uuid4

import modal

from dispatch_capped_continuation import GPU_LIMIT_USD, check_budget, gpu_cost, modal_json


APP_NAME = "sampling-llada-base-math"


def billed_gpu(profile, start, today):
    total = 0.0
    # Modal limits daily reports to 31 days, with an exclusive end.
    while start < today:
        end = min(today, start + timedelta(days=31))
        total += gpu_cost(modal_json(profile, "billing", "report", "--start", start.isoformat(),
                                    "--end", end.isoformat(), "--show-resources", "--json"))
        start = end
    return total + gpu_cost(modal_json(profile, "billing", "report", "--for", "today", "--resolution", "h",
                                       "--show-resources", "--json"))


def monthly_compute_spent(profile):
    summary = modal_json(profile, "billing", "summary", "--for", "this month", "--json")
    breakdown = summary.get("metered_cost_breakdown", {})
    adjustments = summary.get("adjustments", {})
    compute = float(breakdown.get("deployed_apps", 0.0)) + float(breakdown.get("ephemeral_apps", 0.0))
    credits_plus_billed = abs(float(adjustments.get("credits", 0.0))) + float(summary.get("billed_cost", 0.0))
    return max(compute, credits_plus_billed)


def container_hourly_rate(rates, *, cpu_cores=4, mem_gib=32):
    gpu_rate = float(rates["gpu_hour_cost_rtx6000"])
    cpu_rate = float(rates.get("cpu_hour_cost", 0.0))
    mem_rate = float(rates.get("mem_gib_hour_cost", 0.0))
    return gpu_rate + cpu_cores * cpu_rate + mem_gib * mem_rate


def resolve_question_slice(benchmarks, batch_size, question_start, question_end):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.text_generation.math_base_benchmark import validate_question_slice

    if question_start is None and question_end is None:
        return None, None
    if len(benchmarks) != 1:
        raise ValueError("--question-start and --question-end require a single --dataset")
    count = next(iter(benchmarks.values()))
    return validate_question_slice(count, batch_size, question_start, question_end)


def parse_verifier_paths(values, benchmarks):
    if not values:
        return None
    if len(values) == 1 and "=" not in values[0]:
        path = Path(values[0])
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise ValueError("--verifier-path must point inside the volume")
        return values[0]
    mapping = {}
    for entry in values:
        name, sep, rel = entry.partition("=")
        if not sep or name not in benchmarks or name in mapping:
            raise ValueError("Use --verifier-path PATH or repeated --verifier-path DATASET=PATH")
        path = Path(rel)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise ValueError(f"--verifier-path for {name} must point inside the volume")
        mapping[name] = rel
    return mapping


def _check_gpu_budget(profile, billing_start, timeout_minutes, min_timeout_minutes,
                      startup_margin_minutes, cached_timeout_seconds=None):
    apps = modal_json(profile, "app", "list", "--json")
    if any(int(a["tasks"]) for a in apps):
        raise SystemExit(f"{profile} has active Modal tasks")
    today = datetime.now(timezone.utc).date()
    if billing_start > today:
        raise ValueError("--billing-start cannot be in the future")
    spent_gpu = billed_gpu(profile, billing_start, today)
    spent_month = monthly_compute_spent(profile)
    spent = max(spent_gpu, spent_month)
    rates = modal_json(profile, "billing", "rates", "--json")
    gpu_rate = float(rates["gpu_hour_cost_rtx6000"])
    rate = container_hourly_rate(rates)
    extra = {}
    if cached_timeout_seconds is None:
        worker_name = "evaluate"
        affordable = floor((GPU_LIMIT_USD - spent) * 60 / rate - startup_margin_minutes)
        effective_minutes = min(timeout_minutes, affordable)
        if effective_minutes < min_timeout_minutes:
            raise SystemExit(f"{profile} can fund {max(0, affordable)} execution minutes after "
                             f"reserving {startup_margin_minutes} minutes for startup and scale-down")
        timeout_seconds = effective_minutes * 60
        margin_seconds = startup_margin_minutes * 60
        extra.update(timeout_minutes=effective_minutes, requested_timeout_minutes=timeout_minutes,
                     startup_margin_minutes=startup_margin_minutes)
    else:
        worker_name = "evaluate_cached"
        timeout_seconds = cached_timeout_seconds
        margin_seconds = 65
    projected = check_budget(spent, rate, execution_hours=timeout_seconds / 3600,
                             margin_hours=margin_seconds / 3600)
    return {
        "worker_name": worker_name,
        "timeout_seconds": timeout_seconds,
        "margin_seconds": margin_seconds,
        "extra": extra,
        "billing": {
            "gpu_spent_before_usd": spent_gpu,
            "monthly_compute_spent_before_usd": spent_month,
            "monthly_credits_left_before_usd": max(0.0, GPU_LIMIT_USD - spent_month),
            "gpu_ceiling_with_margin_usd": projected,
            "gpu_hour_rate_usd": gpu_rate,
            "container_hour_rate_usd": rate,
            "billing_start": billing_start.isoformat(),
            "timeout_seconds": timeout_seconds,
            "startup_margin_seconds": margin_seconds,
        },
    }


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.text_generation.math_base_benchmark import METHODS, benchmark_counts

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--dataset", required=True, action="append", metavar="NAME[:COUNT]")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--output-dir")
    parser.add_argument("--verifier-path", action="append",
                        help="Volume-relative verifier path or DATASET=PATH mapping")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--question-start", type=int,
                        help="Optional batch-aligned start index for sharded large-dataset runs")
    parser.add_argument("--question-end", type=int,
                        help="Optional exclusive end index (cohort size or multiple of batch-size)")
    parser.add_argument("--record", type=Path, required=True)
    timeout = parser.add_mutually_exclusive_group()
    timeout.add_argument("--timeout-minutes", type=int, help="Maximum execution time, reduced to fit the GPU cap")
    timeout.add_argument("--cached-timeout-seconds", type=int,
                         help="Fixed execution time on the short-startup worker after CPU preparation")
    parser.add_argument("--min-timeout-minutes", type=int, default=1,
                        help="Refuse to submit if the GPU budget cannot fund this execution time")
    parser.add_argument("--startup-margin-minutes", type=int, default=5, choices=(3, 4, 5),
                        help="GPU time reserved for startup and scale-down")
    parser.add_argument("--billing-start", type=date.fromisoformat)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train-verifier", action="store_true")
    parser.add_argument("--cache-neural-backbone", action="store_true")
    parser.add_argument("--collect-rollouts", action="store_true")
    parser.add_argument("--rollout-start", type=int, default=0)
    parser.add_argument("--rollout-count", type=int, default=96)
    parser.add_argument("--rollout-output")
    parser.add_argument("--rollout-batch-size", type=int, default=16)
    parser.add_argument("--train-neural-verifier", action="store_true")
    parser.add_argument("--rollout-input", action="append", default=[])
    parser.add_argument("--max-questions", type=int, default=2500)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    if os.environ.get("MODAL_PROFILE") != args.profile:
        parser.error(f"Set MODAL_PROFILE={args.profile}")
    try:
        benchmarks = benchmark_counts(args.dataset)
    except ValueError as error:
        parser.error(str(error))
    if args.record.exists():
        parser.error(f"Existing dispatch record {args.record}")
    args.record.parent.mkdir(parents=True, exist_ok=True)

    modes = sum(bool(flag) for flag in (args.prepare, args.collect_rollouts, args.train_neural_verifier))
    if modes > 1:
        parser.error("Choose at most one of --prepare, --collect-rollouts, --train-neural-verifier")

    record = {"profile": args.profile, "app": APP_NAME, "benchmarks": benchmarks,
              "submitted_at_utc": datetime.now(timezone.utc).isoformat()}
    if args.prepare:
        if args.question_start is not None or args.question_end is not None:
            parser.error("--question-start and --question-end cannot be combined with --prepare")
        call = modal.Function.from_name(APP_NAME, "prepare").spawn(
            benchmarks, args.train_verifier, args.cache_neural_backbone
        )
        record.update(mode="prepare", train_verifier=args.train_verifier,
                      cache_neural_backbone=args.cache_neural_backbone)
    elif args.collect_rollouts:
        if len(benchmarks) != 1 or not args.rollout_output or args.billing_start is None:
            parser.error("--collect-rollouts requires one --dataset, --rollout-output, and --billing-start")
        if args.timeout_minutes is None or not 1 <= args.min_timeout_minutes <= args.timeout_minutes <= 300:
            parser.error("Use 1 <= --min-timeout-minutes <= --timeout-minutes <= 300")
        out_path = Path(args.rollout_output)
        if out_path.is_absolute() or not out_path.parts or ".." in out_path.parts:
            parser.error("--rollout-output must point inside the volume")
        dataset = next(iter(benchmarks))
        seeds = args.seed or [0, 1]
        budget = _check_gpu_budget(args.profile, args.billing_start, args.timeout_minutes,
                                   args.min_timeout_minutes, args.startup_margin_minutes)
        worker = modal.Function.from_name(APP_NAME, "collect_rollouts").with_options(
            timeout=budget["timeout_seconds"]
        )
        attempt_id = uuid4().hex
        call = worker.spawn(dataset, args.rollout_output, args.rollout_start, args.rollout_count,
                            seeds, attempt_id, batch_size=args.rollout_batch_size)
        record.update(mode="collect_rollouts", dataset=dataset, rollout_output=args.rollout_output,
                      rollout_start=args.rollout_start, rollout_count=args.rollout_count,
                      seeds=seeds, batch_size=args.rollout_batch_size, worker="collect_rollouts",
                      attempt_id=attempt_id, **budget["extra"], **budget["billing"])
    elif args.train_neural_verifier:
        if len(benchmarks) != 1 or not args.output_dir or args.billing_start is None:
            parser.error("--train-neural-verifier requires one --dataset, --output-dir, and --billing-start")
        if args.timeout_minutes is None or not 1 <= args.min_timeout_minutes <= args.timeout_minutes <= 300:
            parser.error("Use 1 <= --min-timeout-minutes <= --timeout-minutes <= 300")
        output = Path(args.output_dir)
        if output.is_absolute() or not output.parts or ".." in output.parts:
            parser.error("--output-dir must point inside the volume")
        for r_in in args.rollout_input:
            rp = Path(r_in)
            if rp.is_absolute() or not rp.parts or ".." in rp.parts:
                parser.error("--rollout-input must point inside the volume")
        dataset = next(iter(benchmarks))
        budget = _check_gpu_budget(args.profile, args.billing_start, args.timeout_minutes,
                                   args.min_timeout_minutes, args.startup_margin_minutes)
        worker = modal.Function.from_name(APP_NAME, "train_neural_verifier_job").with_options(
            timeout=budget["timeout_seconds"]
        )
        attempt_id = uuid4().hex
        call = worker.spawn(dataset, args.output_dir, list(args.rollout_input), attempt_id,
                            max_questions=args.max_questions, epochs=args.epochs)
        record.update(mode="train_neural_verifier", dataset=dataset, output_dir=args.output_dir,
                      rollout_inputs=list(args.rollout_input), max_questions=args.max_questions,
                      epochs=args.epochs, worker="train_neural_verifier_job", attempt_id=attempt_id,
                      **budget["extra"], **budget["billing"])
    else:
        if not args.output_dir or args.billing_start is None:
            parser.error("GPU evaluation requires --output-dir and --billing-start")
        if args.cached_timeout_seconds is None:
            if args.timeout_minutes is None or not 1 <= args.min_timeout_minutes <= args.timeout_minutes <= 300:
                parser.error("Use 1 <= --min-timeout-minutes <= --timeout-minutes <= 300")
        elif not 1 <= args.cached_timeout_seconds <= 600:
            parser.error("--cached-timeout-seconds must be in 1..600")
        if args.train_verifier:
            parser.error("--train-verifier requires --prepare")
        seeds = args.seed or [0]
        methods = args.method or list(METHODS)
        if (not 1 <= args.batch_size <= 8 or len(set(seeds)) != len(seeds)
                or any(not 0 <= seed < 64 for seed in seeds) or len(set(methods)) != len(methods)):
            parser.error("Use a batch size in 1..8 and distinct valid seeds and samplers")
        try:
            question_start, question_end = resolve_question_slice(
                benchmarks, args.batch_size, args.question_start, args.question_end
            )
            verifier_arg = parse_verifier_paths(args.verifier_path, benchmarks)
        except ValueError as error:
            parser.error(str(error))
        output = Path(args.output_dir)
        if output.is_absolute() or not output.parts or ".." in output.parts:
            parser.error("--output-dir must point inside the volume")
        budget = _check_gpu_budget(args.profile, args.billing_start, args.timeout_minutes,
                                   args.min_timeout_minutes, args.startup_margin_minutes,
                                   cached_timeout_seconds=args.cached_timeout_seconds)
        worker_name = budget["worker_name"]
        worker = modal.Function.from_name(APP_NAME, worker_name).with_options(
            timeout=budget["timeout_seconds"]
        )
        attempt_id = uuid4().hex
        spawn_kwargs = dict(batch_size=args.batch_size, question_start=question_start,
                            question_end=question_end)
        if verifier_arg is not None:
            spawn_kwargs["verifier_path"] = verifier_arg
        call = worker.spawn(benchmarks, seeds, methods, args.output_dir, attempt_id, **spawn_kwargs)
        record.update(mode="evaluate", seeds=seeds, methods=methods, output_dir=args.output_dir,
                      verifier_path=verifier_arg, batch_size=args.batch_size,
                      question_start=question_start, question_end=question_end,
                      worker=worker_name, attempt_id=attempt_id,
                      **budget["extra"], **budget["billing"])
    record["call_id"] = call.object_id
    args.record.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
