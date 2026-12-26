"""Queue durable GSM8K paper comparison jobs on a deployed Modal app.

Deploy first with ``modal deploy modal/run_paper_two_temperatures.py``.
The manifest is updated after every accepted call so an interrupted dispatch
can safely continue without submitting the same chunk twice.
"""

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import modal


APP_NAME = "sampling-paper-two-temperatures"
METHODS = ("Base", "TLC", "ReMDM-Loop")


def _profile() -> str:
    return subprocess.check_output(
        ["python", "-m", "modal", "profile", "current"], text=True
    ).strip()


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, default=300)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seeds-per-job", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--output-dir", default="outputs/text/shared-gsm8k-300x64")
    parser.add_argument("--manifest", type=Path, default=Path("reports/modal-text-2026-11-27/shared-gsm8k-dispatch.json"))
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--check-calls", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()

    if _profile() != "rlwithnam":
        raise SystemExit("Switch to rlwithnam first: modal profile activate rlwithnam")
    selected = tuple(part.strip() for part in args.methods.split(","))
    if not selected or len(set(selected)) != len(selected) or any(part not in METHODS for part in selected):
        parser.error("--methods must list unique names from Base,TLC,ReMDM-Loop")
    if not 1 <= args.questions <= 300 or not 1 <= args.samples <= 64:
        parser.error("--questions must be 1..300 and --samples must be 1..64")
    if args.seeds_per_job < 1 or args.batch_size < 1:
        parser.error("--seeds-per-job and --batch-size must be positive")
    if Path(args.output_dir).is_absolute() or ".." in Path(args.output_dir).parts:
        parser.error("--output-dir must be relative to the sampling-data volume")
    if sum((args.status, args.summarize, args.check_calls, args.retry_failed)) > 1:
        parser.error("choose one of --status, --summarize, --check-calls, or --retry-failed")

    if args.status or args.summarize:
        name = "progress" if args.status else "summarize"
        result = modal.Function.from_name(APP_NAME, name).remote(
            args.questions, args.samples, ",".join(selected), args.output_dir
        )
        print(json.dumps(result, indent=2))
        return

    configuration = {
        "profile": "rlwithnam", "app": APP_NAME, "questions": args.questions,
        "samples": args.samples, "seeds_per_job": args.seeds_per_job,
        "batch_size": args.batch_size, "methods": selected,
        "output_dir": args.output_dir,
    }
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text())
        if manifest.get("configuration") != json.loads(json.dumps(configuration)):
            raise SystemExit(f"Existing manifest has different settings: {args.manifest}")
    else:
        manifest = {"configuration": configuration, "calls": {}}
        _save(args.manifest, manifest)

    function = modal.Function.from_name(APP_NAME, "run_chunk")
    if args.check_calls or args.retry_failed:
        counts = {"complete": 0, "running_or_queued": 0, "failed": 0}
        for key, record in manifest["calls"].items():
            try:
                modal.FunctionCall.from_id(record["call_id"]).get(timeout=0.1)
            except TimeoutError:
                counts["running_or_queued"] += 1
            except Exception as exc:
                counts["failed"] += 1
                print(f"Failed {key}: {type(exc).__name__}: {exc}", flush=True)
                if args.retry_failed:
                    method, interval = key.split(":")
                    first_seed, last_seed = map(int, interval.split("-"))
                    call = function.spawn(
                        method, first_seed, last_seed - first_seed + 1,
                        args.questions, args.output_dir, args.batch_size,
                    )
                    record.setdefault("previous_calls", []).append(record["call_id"])
                    record["call_id"] = call.object_id
                    record["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
                    _save(args.manifest, manifest)
                    print(f"Retried {key}: {call.object_id}", flush=True)
            else:
                counts["complete"] += 1
        print(json.dumps(counts, indent=2), flush=True)
        return

    for method in selected:
        for first_seed in range(0, args.samples, args.seeds_per_job):
            count = min(args.seeds_per_job, args.samples - first_seed)
            key = f"{method}:{first_seed:02d}-{first_seed + count - 1:02d}"
            if key in manifest["calls"]:
                print(f"Already dispatched {key}: {manifest['calls'][key]['call_id']}", flush=True)
                continue
            call = function.spawn(method, first_seed, count, args.questions, args.output_dir, args.batch_size)
            manifest["calls"][key] = {
                "call_id": call.object_id,
                "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            _save(args.manifest, manifest)
            print(f"Dispatched {key}: {call.object_id}", flush=True)
    print(f"Queued {len(manifest['calls'])} chunks; manifest: {args.manifest}", flush=True)


if __name__ == "__main__":
    main()
