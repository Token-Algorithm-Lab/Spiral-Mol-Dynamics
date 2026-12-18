#!/usr/bin/env python3
"""Run prospective protein-only holdouts against stock 2026.3 on V100-8."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

import benchmark_spiral_vs_stock_five_target_v1008 as legacy


BASE = Path("/home/ubuntu/spiral-esp-audit/holdout-v1008-20261015-v2-r2")
ROOT = BASE / "performance-abba-a"
SEQUENCE = ("stock-a", "spiral-a", "spiral-b", "stock-b")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run_target(target: str) -> dict:
    rows = [legacy.run_arm(target, label, 50000, 5000, ROOT / "pairs")
            for label in SEQUENCE]
    rates = {engine: statistics.mean(row["ns_day"] for row in rows
                                     if row["engine"] == engine)
             for engine in ("stock", "spiral")}
    result = {"target": target, "rows": rows, "rates_ns_day": rates,
              "spiral_over_stock": rates["spiral"] / rates["stock"]}
    write_new(ROOT / "pairs" / target / "result.json", result)
    print(f"TARGET_COMPLETE {target} {result['spiral_over_stock']:.6f}x", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("canary", "benchmark"))
    args = parser.parse_args()
    preparation = json.loads((BASE / "preparation-state.json").read_text())
    if preparation["status"] != "PREPARED_FIVE":
        raise RuntimeError("five prepared holdouts are required")
    prepared = [row for row in preparation["attempts"] if row["status"] == "PREPARED"]
    if len(prepared) != 5:
        raise RuntimeError(f"unexpected prepared count: {len(prepared)}")
    targets = [row["pdb_id"].lower() for row in prepared]
    legacy.ROOT = ROOT
    legacy.ASSIGNMENTS = {
        target: {"gpu": index, "cpu": index if index < 4 else 20}
        for index, target in enumerate(targets)
    }
    legacy.TPR_HASHES = {row["pdb_id"].lower():
                         (row["hashes"]["stock_tpr"], row["hashes"]["spiral_tpr"])
                         for row in prepared}
    legacy.tpr_for = lambda target, engine: BASE / target / f"{engine}.tpr"
    legacy.preflight()
    if args.phase == "canary":
        ROOT.mkdir()
        rows = []
        for target in targets:
            for engine in ("stock", "spiral"):
                rows.append(legacy.run_arm(target, f"{engine}-a", 5000, 500,
                                           ROOT / "canary"))
        write_new(ROOT / "canary.json", {"status": "PASS", "rows": rows,
                                         "targets": targets})
        print("CANARY_PASS", flush=True)
        return
    canary = json.loads((ROOT / "canary.json").read_text())
    if canary["status"] != "PASS" or canary["targets"] != targets:
        raise RuntimeError("matching canary has not passed")
    (ROOT / "pairs").mkdir()
    state = {
        "schema": "spiral.md.prospective-holdout-abba/v1",
        "status": "RUNNING", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Five prospectively sampled protein-only targets; V100-SXM2 50k-step ABBA",
        "selection_sha256": preparation["selection_sha256"],
        "preparation_state_sha256": sha256(BASE / "preparation-state.json"),
        "benchmark_script_sha256": sha256(Path(__file__).resolve()),
        "targets": targets, "sequence": SEQUENCE,
        "assignments": legacy.ASSIGNMENTS, "steps_per_arm": 50000,
        "resetstep": 5000, "nstlist_requested": 100,
        "output_cadence_aligned": True,
        "stock_version": "unmodified GROMACS 2026.3",
        "spiral_build": "2026.3 dynamic-width GPU final-pairlist candidate",
        "accuracy_status": "NOT_AUDITED_FOR_NEW_TARGETS",
        "claim_boundary": "Throughput screen only; no equal-error generality certification",
        "results": [],
    }
    write_new(ROOT / "contract.json", state)
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = {pool.submit(run_target, target): target for target in targets}
            for future in as_completed(futures):
                state["results"].append(future.result())
        state["results"].sort(key=lambda row: targets.index(row["target"]))
        ratios = [row["spiral_over_stock"] for row in state["results"]]
        state["geometric_mean_spiral_over_stock"] = math.exp(
            statistics.mean(math.log(value) for value in ratios))
        state["minimum_ratio"] = min(ratios)
        state["maximum_ratio"] = max(ratios)
        state["status"] = "ABBA_COMPLETE"
        state["completed_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        state["status"] = "FAILED"
        state["error"] = str(error)
        state["completed_utc"] = datetime.now(timezone.utc).isoformat()
        write_new(ROOT / "failed-result.json", state)
        raise
    write_new(ROOT / "result.json", state)
    print(f"ABBA_COMPLETE GM={state['geometric_mean_spiral_over_stock']:.6f}x", flush=True)


if __name__ == "__main__":
    main()
