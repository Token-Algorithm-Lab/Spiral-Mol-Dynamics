#!/usr/bin/env python3
"""Finish one transport-interrupted ABBA without rerunning completed MD arms."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import re
import statistics

import benchmark_spiral_vs_stock_five_target_v1008 as bench


def verify_existing(target: str, label: str) -> dict:
    engine = label.split("-")[0]
    folder = bench.ROOT / "pairs" / target / label
    spec = json.loads((folder / "spec.json").read_text())
    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt.get("status") != "PASS" or receipt.get("exit_code") != 0:
        raise RuntimeError(f"unaccepted execution receipt: {target} {label}")
    for output in spec["expected_outputs"]:
        if not bench.Path(output).is_file():
            raise RuntimeError(f"missing declared output: {output}")
    command = spec["command"]
    if (command[command.index("-nsteps") + 1] != "50000"
            or command[command.index("-nstlist") + 1] != "100"):
        raise RuntimeError(f"protocol mismatch: {target} {label}")
    tpr = bench.tpr_for(target, engine)
    if command[command.index("-s") + 1] != str(tpr):
        raise RuntimeError(f"TPR path mismatch: {target} {label}")
    log = (folder / "run.log").read_text(errors="replace")
    stdout = (folder / "mdrun.stdout").read_text(errors="replace")
    stderr = (folder / "mdrun.stderr").read_text(errors="replace")
    combined = log + stdout + stderr
    for marker in ("Finished mdrun", "PME tasks will do all aspects on the GPU",
                   "PP task will update and constrain coordinates on the GPU"):
        if marker not in combined:
            raise RuntimeError(f"missing path marker {marker}: {target} {label}")
    if re.search(r"Constraint error|can not be settled|\bnan\b|LINCS WARNING", combined, re.I):
        raise RuntimeError(f"unstable run: {target} {label}")
    active = combined.count("Spiral-MD general GPU full list active:")
    fallback = combined.count("Spiral-MD GPU full list fell back to GROMACS:")
    if (engine == "spiral" and (active != 1 or fallback)) or (engine == "stock" and (active or fallback)):
        raise RuntimeError(f"wrong short-range path: {target} {label}")
    rates = re.findall(r"^Performance:\s+([0-9.]+)", log, re.M)
    if len(rates) != 1:
        raise RuntimeError(f"performance line mismatch: {target} {label}")
    return {
        "target": target, "label": label, "engine": engine,
        "assignment": bench.ASSIGNMENTS[target], "ns_day": float(rates[0]),
        "steps": 50000, "tpr_sha256": bench.sha256(tpr),
        "receipt_sha256": bench.sha256(folder / "receipt.json"),
        "log_sha256": bench.sha256(folder / "run.log"),
        "stdout_sha256": bench.sha256(folder / "mdrun.stdout"),
        "stderr_sha256": bench.sha256(folder / "mdrun.stderr"),
    }


def main() -> None:
    bench.preflight()
    if (bench.ROOT / "pairs/9nwy/stock-b").exists():
        raise RuntimeError("stock-b already exists; inspect before recovery")
    for target in bench.ASSIGNMENTS:
        for label in bench.SEQUENCE:
            if (target, label) != ("9nwy", "stock-b"):
                verify_existing(target, label)
    bench.run_arm("9nwy", "stock-b", 50000, 5000, bench.ROOT / "pairs")

    results = []
    for target in bench.ASSIGNMENTS:
        rows = [verify_existing(target, label) for label in bench.SEQUENCE]
        rates = {engine: statistics.mean(row["ns_day"] for row in rows if row["engine"] == engine)
                 for engine in ("stock", "spiral")}
        ranges = {engine: (max(row["ns_day"] for row in rows if row["engine"] == engine)
                           - min(row["ns_day"] for row in rows if row["engine"] == engine))
                  / rates[engine] * 100 for engine in ("stock", "spiral")}
        results.append({"target": target, "rows": rows, "rates_ns_day": rates,
                        "within_arm_range_percent": ranges,
                        "spiral_over_stock": rates["spiral"] / rates["stock"]})
    ratios = [row["spiral_over_stock"] for row in results]
    report = {
        "schema": "spiral.md.spiral-stock-five-target-abba-recovered/v1",
        "status": "ABBA_COMPLETE",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source_contract_sha256": bench.sha256(bench.ROOT / "contract.json"),
        "failed_launcher_result_sha256": bench.sha256(bench.ROOT / "result.json"),
        "recovery_reason": "SSH output pipe broke after 9NWY spiral-b PASS; only missing stock-b was run anew",
        "steps_per_arm": 50000, "resetstep": 5000, "nstlist_requested": 100,
        "sequence": bench.SEQUENCE, "results": results,
        "geometric_mean_spiral_over_stock": math.prod(ratios) ** (1 / len(ratios)),
        "minimum_ratio": min(ratios), "maximum_ratio": max(ratios),
    }
    bench.write_new(bench.ROOT / "recovered-result.json", report)
    print(json.dumps({"status": report["status"],
                      "geometric_mean_spiral_over_stock": report["geometric_mean_spiral_over_stock"],
                      "targets": [{"target": row["target"], **row["rates_ns_day"],
                                   "ratio": row["spiral_over_stock"]} for row in results]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
