"""Modal spend guard: refuse a launch unless its worst-case cost leaves a reserve in the workspace.

Remaining credit is estimated as MONTHLY_CREDIT - credits used this month - billed cost, from
``modal billing summary --json``. The worst case of a launch is its timeout x hourly rate x containers.

    python modal/budget.py --profile teleport                      # print the estimate
    python modal/budget.py --profile teleport --gpu H100 --hours 2 --containers 3   # exit 1 if unaffordable
"""

import argparse
from decimal import Decimal
import json
import os
import subprocess
import sys

MONTHLY_CREDIT = Decimal(os.environ.get("MODAL_MONTHLY_CREDIT", "30"))
RESERVE = Decimal(os.environ.get("MODAL_RESERVE", "2"))
# Rates from `modal billing rates` (2026-12-29): GPU $/h, CPU $/core/h, memory $/GiB/h.
GPU_RATE = {"H100": Decimal("4.29"), "A100-80GB": Decimal("2.69"), "A100": Decimal("2.19"),
            "L40S": Decimal("1.99"), "A10G": Decimal("0.99"), "B200": Decimal("7.49"), "none": Decimal(0)}
CPU_RATE, MEM_RATE = Decimal("0.0473"), Decimal("0.008")


def remaining(profile):
    out = subprocess.run(["modal", "billing", "summary", "--json"], check=True, capture_output=True, text=True,
                         env={**os.environ, "MODAL_PROFILE": profile}).stdout
    data = json.loads(out)
    used = -Decimal(data["adjustments"].get("credits", "0")) + Decimal(data["billed_cost"])
    return MONTHLY_CREDIT - used, used


def hourly(gpu, cpu, memory_gib):
    return GPU_RATE[gpu] + CPU_RATE * cpu + MEM_RATE * memory_gib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--gpu", default="none", choices=sorted(GPU_RATE))
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument("--memory-gib", type=int, default=64)
    parser.add_argument("--hours", type=Decimal, default=Decimal(0))
    parser.add_argument("--containers", type=int, default=1)
    args = parser.parse_args()
    left, used = remaining(args.profile)
    worst = hourly(args.gpu, args.cpu, args.memory_gib) * args.hours * args.containers
    affordable = worst <= left - RESERVE
    print(f"{args.profile}: used ${used:.2f}, est. left ${left:.2f}, launch worst case ${worst:.2f}, "
          f"reserve ${RESERVE}: {'OK' if affordable else 'REFUSE'}")
    sys.exit(0 if affordable else 1)


if __name__ == "__main__":
    main()
