#!/usr/bin/env python3
"""Compatibility screen for non-protein Spiral-MD systems on V100-8."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import benchmark_spiral_vs_stock_five_target_v1008 as bench


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
ROOT = AUDIT / "crossclass-20261015-screen-a"
CASES = {
    "water": {
        "prepared": AUDIT / "crossclass-20261015-d/water",
        "gpu": 0, "cpu": 0,
        "hashes": (
            "413344b9869c8f29291f6d0ec26725c99b23367311b8ba4f6fb1f9ec0bcd2e08",
            "bd656ae717014b0c307ecff4423c98fd36c7432a799c173589659e663631d030",
        ),
    },
    "dna": {
        "prepared": AUDIT / "crossclass-20261015-f/dna",
        "gpu": 1, "cpu": 1,
        "hashes": (
            "ac1a55fc2a30ae8e26f6a7a6dfc154a95724247b424dca93614adb8f8f12560a",
            "15e73deafb011933bf29f4d35eaa5bba6b7567ddeb72ffca63be688880213c5f",
        ),
    },
    "membrane": {
        "prepared": AUDIT / "crossclass-20261015-h/membrane",
        "gpu": 2, "cpu": 2,
        "hashes": (
            "76561f985b57512200ef69a2bed9b306b75e4b6327564b2574098e50877a59ad",
            "1ab0181a7f18de5834376c920351e8a52d787811b570f927c0af4a73b1fbe947",
        ),
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    cases = {name: CASES[name] for name in args.cases}
    bench.TPR_HASHES = {case: row["hashes"] for case, row in cases.items()}
    bench.ASSIGNMENTS = {case: {"gpu": row["gpu"], "cpu": row["cpu"]}
                         for case, row in cases.items()}
    bench.tpr_for = lambda case, engine: CASES[case]["prepared"] / f"{engine}.tpr"
    bench.preflight()
    args.root.mkdir(exist_ok=False)
    result = {
        "schema": "spiral.md.crossclass-compatibility/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "5000-step NVT compatibility probe; not an error or production throughput claim",
        "build_hashes": {str(path): digest for path, digest in bench.BUILD_HASHES.items()},
        "cases": {},
    }
    try:
        for case, row in cases.items():
            entry = {
                "prepared_result": str(row["prepared"] / "preparation-result.json"),
                "prepared_result_sha256": bench.sha256(row["prepared"] / "preparation-result.json"),
                "tpr_sha256": dict(zip(("stock", "spiral"), row["hashes"])),
                "arms": {},
            }
            result["cases"][case] = entry
            for engine in ("stock", "spiral"):
                try:
                    entry["arms"][engine] = {
                        "status": "PASS",
                        "result": bench.run_arm(case, engine, 5000, 500, args.root),
                    }
                except Exception as error:
                    entry["arms"][engine] = {"status": "FAIL", "error": repr(error)}
                    print(f"ARM_FAIL {case} {engine} {error!r}", flush=True)
            entry["status"] = "PASS" if all(
                arm["status"] == "PASS" for arm in entry["arms"].values()) else "FAIL"
            (args.root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        result["status"] = "SCREEN_COMPLETE"
    except Exception as error:
        result["status"] = "SCREEN_ERROR"
        result["error"] = repr(error)
        raise
    finally:
        result["completed_utc"] = datetime.now(timezone.utc).isoformat()
        (args.root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({case: row["status"] for case, row in result["cases"].items()}), flush=True)


if __name__ == "__main__":
    main()
