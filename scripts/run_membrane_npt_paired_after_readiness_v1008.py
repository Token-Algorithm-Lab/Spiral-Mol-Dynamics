#!/usr/bin/env python3
"""Run the frozen three-seed membrane NPT stock/Spiral paired gate."""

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
SOURCE = AUDIT / "membrane-npt-readiness-20261015-c"
ROOT = Path(os.environ.get(
    "SPIRAL_MEMBRANE_NPT_PAIRED_ROOT",
    AUDIT / "membrane-npt-paired-20261015-a",
))
CONTRACT = AUDIT / "spiral_md_membrane_npt_paired_gate_20261015.json"
CANDIDATE = AUDIT / "spiral-md-npt-dynamic-box-candidate-20261015-e"
GPU_CPU = {1: (4, 20), 2: (5, 21), 3: (6, 22)}


def main() -> None:
    contract = json.loads(CONTRACT.read_text())
    if bench.sha256(SOURCE / "state.json") != contract["source"]["state_sha256"]:
        raise RuntimeError("source readiness state identity changed")
    for seed in contract["seeds"]:
        hashes = contract["source"]["seed_terminal_sha256"][f"seed-{seed}"]
        folder = SOURCE / f"seed-{seed}"
        if bench.sha256(folder / "run.part0002.gro") != hashes["gro"]:
            raise RuntimeError(f"source GRO identity changed for seed {seed}")
        if bench.sha256(folder / "run.cpt") != hashes["cpt"]:
            raise RuntimeError(f"source CPT identity changed for seed {seed}")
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
        "schema": "spiral.md.membrane-npt-paired/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": bench.sha256(CONTRACT),
        "executor_sha256": bench.sha256(Path(__file__).resolve()),
        "pairs": {},
    }
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    assignments = {}
    tprs = {}
    for seed in contract["seeds"]:
        key = f"membrane-ready-seed-{seed}"
        gpu, cpu = GPU_CPU[seed]
        assignments[key] = {"gpu": gpu, "cpu": cpu}
        frame = SOURCE / f"seed-{seed}" / "run.part0002.gro"
        for engine in ("stock", "spiral"):
            tprs[(key, engine)] = npt.prepare_tpr(
                "membrane", engine, frame, ROOT / "inputs" / key)
    bench.ASSIGNMENTS = assignments
    bench.tpr_for = lambda key, engine: tprs[(key, engine)]

    canary_key = "membrane-ready-seed-1"
    state["canary"] = bench.run_arm(
        canary_key, "spiral", 100, 10, ROOT / "canary")
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print("PAIRED_NPT_CANARY_PASS", flush=True)

    def run_pair(seed: int) -> tuple[str, dict]:
        key = f"membrane-ready-seed-{seed}"
        rows = {
            engine: bench.run_arm(key, engine, 50000, 5000, ROOT / "production-runs")
            for engine in ("stock", "spiral")
        }
        atoms, _ = npt.dynamics.parse_gro(SOURCE / f"seed-{seed}" / "run.part0002.gro")
        stats = {
            engine: npt.run_stats(
                key, engine, ROOT / "production-runs" / key / engine, atoms)
            for engine in ("stock", "spiral")
        }
        score = npt.score_pair(stats["stock"], stats["spiral"], contract["gates"])
        score["runtime"] = rows
        score["seed"] = seed
        return key, score

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run_pair, seed) for seed in contract["seeds"]]
        for future in as_completed(futures):
            key, score = future.result()
            state["pairs"][key] = score
            (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
            print(f"PAIR_COMPLETE {key} {score['status']}", flush=True)

    ordered = [state["pairs"][f"membrane-ready-seed-{seed}"] for seed in contract["seeds"]]
    stock_pressure = statistics.fmean(pair["stock"]["pressure_bar"]["mean"] for pair in ordered)
    spiral_pressure = statistics.fmean(pair["spiral"]["pressure_bar"]["mean"] for pair in ordered)
    target_gate = contract["gates"]["absolute_three_seed_pressure_target_delta_bar_max"]
    aggregate = {
        "stock_pressure_bar_mean": stock_pressure,
        "spiral_pressure_bar_mean": spiral_pressure,
        "pressure_mean_delta_bar": abs(spiral_pressure - stock_pressure),
        "stock_pressure_target_check": abs(stock_pressure - 1.0) <= target_gate,
        "spiral_pressure_target_check": abs(spiral_pressure - 1.0) <= target_gate,
        "pressure_pair_delta_check": abs(spiral_pressure - stock_pressure)
        <= contract["gates"]["candidate_baseline_pressure_target_mean_delta_bar_max"],
    }
    all_pass = (
        len(ordered) == contract["gates"]["required_seed_pairs"]
        and all(pair["status"] == "PASS" for pair in ordered)
        and all(value for key, value in aggregate.items() if key.endswith("_check"))
    )
    state.update({
        "aggregate": aggregate,
        "status": contract["decision"]["pass"] if all_pass else contract["decision"]["fail"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print(state["status"], flush=True)


if __name__ == "__main__":
    main()
