#!/usr/bin/env python3
"""Run frozen three-seed water and DNA NPT stock/Spiral paired gates."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics

import benchmark_spiral_vs_stock_five_target_v1008 as bench
import run_spiral_md_crossclass_npt_dynamic_box_v1008 as npt


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
SOURCE = AUDIT / "water-dna-npt-readiness-20261015-a"
ROOT = Path(os.environ.get(
    "SPIRAL_WATER_DNA_NPT_PAIRED_ROOT",
    AUDIT / "water-dna-npt-paired-20261015-a",
))
CONTRACT = AUDIT / "spiral_md_water_dna_npt_paired_gate_20261015.json"
CANDIDATE = AUDIT / "spiral-md-npt-dynamic-box-candidate-20261015-e"
ASSIGNMENTS = {
    ("water", 1): (0, 0), ("water", 2): (1, 1), ("water", 3): (2, 2),
    ("dna", 1): (3, 3), ("dna", 2): (4, 20), ("dna", 3): (5, 21),
}


def main() -> None:
    contract = json.loads(CONTRACT.read_text())
    if bench.sha256(SOURCE / "state.json") != contract["source"]["state_sha256"]:
        raise RuntimeError("source readiness state identity changed")
    for target in contract["targets"]:
        for seed in contract["seeds"]:
            key = f"{target}-seed-{seed}"
            hashes = contract["source"]["terminal_sha256"][key]
            folder = SOURCE / "runs" / key
            if bench.sha256(folder / "run.part0002.gro") != hashes["gro"]:
                raise RuntimeError(f"source GRO identity changed: {key}")
            if bench.sha256(folder / "run.cpt") != hashes["cpt"]:
                raise RuntimeError(f"source CPT identity changed: {key}")
    if bench.sha256(CANDIDATE / "build/lib/libgromacs.so.11.0.0") != contract[
            "candidate"]["core_sha256"]:
        raise RuntimeError("candidate core identity changed")
    if bench.sha256(CANDIDATE / "plugin/libspiralpairlist-general.so") != contract[
            "candidate"]["pairlist_plugin_sha256"]:
        raise RuntimeError("candidate pairlist identity changed")
    bench.preflight()
    bench.CANDIDATE = CANDIDATE
    original_option = bench.option

    def preserve_tpr_nstlist(command: list[str], key: str, value: str) -> None:
        if key == "-nstlist":
            if value != "100":
                raise RuntimeError(f"unexpected helper nstlist override: {value}")
            return
        original_option(command, key, value)

    bench.option = preserve_tpr_nstlist
    ROOT.mkdir(exist_ok=False)
    state = {
        "schema": "spiral.md.water-dna-npt-paired/v1", "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": bench.sha256(CONTRACT),
        "executor_sha256": bench.sha256(Path(__file__).resolve()), "pairs": {},
    }
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")

    assignments = {}
    tprs = {}
    for target in contract["targets"]:
        for seed in contract["seeds"]:
            key = f"{target}-ready-seed-{seed}"
            gpu, cpu = ASSIGNMENTS[(target, seed)]
            assignments[key] = {"gpu": gpu, "cpu": cpu}
            frame = SOURCE / "runs" / f"{target}-seed-{seed}" / "run.part0002.gro"
            for engine in ("stock", "spiral"):
                tprs[(key, engine)] = npt.prepare_tpr(
                    target, engine, frame, ROOT / "inputs" / key)
    bench.ASSIGNMENTS = assignments
    bench.tpr_for = lambda key, engine: tprs[(key, engine)]

    state["canary"] = bench.run_arm(
        "water-ready-seed-1", "spiral", 100, 10, ROOT / "canary")
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print("PAIRED_NPT_CANARY_PASS", flush=True)

    def run_pair(target: str, seed: int) -> tuple[str, dict]:
        key = f"{target}-ready-seed-{seed}"
        rows = {
            engine: bench.run_arm(key, engine, 50000, 5000, ROOT / "production-runs")
            for engine in ("stock", "spiral")
        }
        frame = SOURCE / "runs" / f"{target}-seed-{seed}" / "run.part0002.gro"
        atoms, _ = npt.dynamics.parse_gro(frame)
        stats = {
            engine: npt.run_stats(
                key, engine, ROOT / "production-runs" / key / engine, atoms)
            for engine in ("stock", "spiral")
        }
        score = npt.score_pair(stats["stock"], stats["spiral"], contract["gates"])
        score.update({"runtime": rows, "target": target, "seed": seed})
        return key, score

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(run_pair, target, seed)
                   for target in contract["targets"] for seed in contract["seeds"]]
        for future in as_completed(futures):
            key, score = future.result()
            state["pairs"][key] = score
            (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
            print(f"PAIR_COMPLETE {key} {score['status']}", flush=True)

    aggregates = {}
    all_pass = True
    for target in contract["targets"]:
        rows = [state["pairs"][f"{target}-ready-seed-{seed}"] for seed in contract["seeds"]]
        stock_pressure = statistics.fmean(row["stock"]["pressure_bar"]["mean"] for row in rows)
        spiral_pressure = statistics.fmean(row["spiral"]["pressure_bar"]["mean"] for row in rows)
        target_gate = contract["gates"]["absolute_three_seed_pressure_target_delta_bar_max"][target]
        pair_gate = contract["gates"]["three_seed_candidate_baseline_pressure_delta_bar_max"][target]
        checks = {
            "stock_pressure_target": abs(stock_pressure - 1.0) <= target_gate,
            "spiral_pressure_target": abs(spiral_pressure - 1.0) <= target_gate,
            "pressure_pair_delta": abs(spiral_pressure - stock_pressure) <= pair_gate,
        }
        aggregates[target] = {
            "stock_pressure_bar_mean": stock_pressure,
            "spiral_pressure_bar_mean": spiral_pressure,
            "pressure_mean_delta_bar": abs(spiral_pressure - stock_pressure),
            "checks": checks,
        }
        all_pass = all_pass and all(checks.values()) and all(row["status"] == "PASS" for row in rows)
    state.update({
        "aggregates": aggregates,
        "status": contract["decision"]["pass"] if all_pass else contract["decision"]["fail"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print(state["status"], flush=True)


if __name__ == "__main__":
    main()
