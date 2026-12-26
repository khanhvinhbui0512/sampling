"""Combine paper-protocol GSM8K seeds downloaded from separate Modal volumes."""

import argparse
import json
from pathlib import Path

from .paper_feedback import FEEDBACK_BASELINES, FEEDBACK_MOMENTUM
from .paper_metrics import FEEDBACK_COMPARISON, summarize_results


def merge(slices, *, questions=300, include_vgb=False, include_vgb_momentum=False,
          include_vgb_momentum_constant=False, feedback_comparison=False,
          include_feedback_baselines=False):
    seed_roots = {}
    sources = []
    for specification in slices:
        try:
            first_text, last_text, folder = specification.split(":", 2)
            first, last = int(first_text), int(last_text)
        except (ValueError, TypeError) as error:
            raise ValueError("Slice must be FIRST:LAST:LOCAL_DIRECTORY") from error
        root = Path(folder)
        if first < 0 or last < first or last >= 64 or not root.is_dir():
            raise ValueError(f"Invalid seed slice: {specification}")
        for seed in range(first, last + 1):
            if seed in seed_roots:
                raise ValueError(f"Seed {seed} appears in two slices")
            seed_roots[seed] = root
        sources.append({"first_seed": first, "last_seed": last, "directory": str(root)})
    if not seed_roots or sorted(seed_roots) != list(range(len(seed_roots))):
        raise ValueError("Seed slices must cover a contiguous range beginning at 0")
    if feedback_comparison:
        methods = FEEDBACK_COMPARISON
        if include_vgb_momentum:
            methods += ("VGB-Momentum", FEEDBACK_MOMENTUM)
        if include_feedback_baselines:
            methods += ("TLC", "ReMDM-Loop", *FEEDBACK_BASELINES)
        report = summarize_results(Path("."), methods, questions, len(seed_roots), seed_roots=seed_roots)
        report["source_slices"] = sources
        return report
    methods = ["Base", "TLC", "ReMDM-Loop"]
    if include_vgb:
        methods.append("VGB")
    if include_vgb_momentum:
        methods.append("VGB-Momentum")
    if include_vgb_momentum_constant:
        methods.append("VGB-Momentum-Constant")
    report = summarize_results(Path("."), methods, questions, len(seed_roots), seed_roots=seed_roots)
    report["source_slices"] = sources
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", action="append", required=True,
                        help="FIRST:LAST:LOCAL_DIRECTORY; repeat for each workspace")
    parser.add_argument("--questions", type=int, default=300)
    parser.add_argument("--include-vgb", action="store_true",
                        help="Also score VGB from the VGB subdirectory of each seed slice")
    parser.add_argument("--include-vgb-momentum", action="store_true",
                        help="Also score VGB-Momentum (on both checkpoints with --feedback-comparison)")
    parser.add_argument("--include-vgb-momentum-constant", action="store_true",
                        help="Also score the constant verifier control from each seed slice")
    parser.add_argument("--feedback-comparison", action="store_true",
                        help="Score the 2-by-2 original/feedback checkpoint comparison")
    parser.add_argument("--include-feedback-baselines", action="store_true",
                        help="Score TLC and ReMDM-Loop on both checkpoints in the feedback comparison")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = merge(args.slice, questions=args.questions, include_vgb=args.include_vgb,
                   include_vgb_momentum=args.include_vgb_momentum,
                   include_vgb_momentum_constant=args.include_vgb_momentum_constant,
                   feedback_comparison=args.feedback_comparison,
                   include_feedback_baselines=args.include_feedback_baselines)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(output), "seeds": report["seeds"],
                      "pass_at_4": {method: metrics["pass_at_k"].get("4", {}).get("rate")
                                     for method, metrics in report["methods"].items()}}, indent=2))


if __name__ == "__main__":
    main()
