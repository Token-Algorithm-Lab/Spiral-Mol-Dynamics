#!/usr/bin/env python3
"""Run the frozen 100 ps water-NVT confirmatory gate on V100-8."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics

import benchmark_spiral_vs_stock_five_target_v1008 as bench
import run_spiral_md_crossclass_short_dynamics_v1008 as dynamics


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
SOURCE = AUDIT / "crossclass-short-dynamics-20261015-d"
STATIC = AUDIT / "crossclass-multiframe-20261015-b"
CONTRACT = AUDIT / "spiral_md_water_nvt_confirmatory_gate_20261015.json"
ROOT = Path(os.environ.get(
    "SPIRAL_CONFIRM_ROOT", AUDIT / "water-nvt-confirmatory-20261015-a"))


def main() -> None:
    contract = json.loads(CONTRACT.read_text())
    source_state = SOURCE / "state.json"
    if dynamics.sha(source_state) != contract["source_short_dynamics_state_sha256"]:
        raise RuntimeError("source short-dynamics state identity changed")
    bench.preflight()

    benchmark_option = bench.option

    def preserve_tpr_nstlist(command: list[str], key: str, value: str) -> None:
        if key == "-nstlist":
            if value != "100":
                raise RuntimeError(f"unexpected helper nstlist override: {value}")
            return
        benchmark_option(command, key, value)

    bench.option = preserve_tpr_nstlist
    keys = [f"water-confirm-seed-{index}-nvt" for index in (1, 2, 3)]
    for index, key in enumerate(keys):
        bench.ASSIGNMENTS[key] = {"gpu": index, "cpu": index}

    def tpr_for(target: str, engine: str) -> Path:
        seed = int(target.split("-")[3])
        return SOURCE / "inputs" / f"water-seed-{seed}-nvt" / f"{engine}.tpr"

    bench.tpr_for = tpr_for
    ROOT.mkdir(exist_ok=False)
    state = {
        "schema": "spiral.md.water-nvt-confirmatory/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": dynamics.sha(CONTRACT),
        "executor_sha256": dynamics.sha(Path(__file__).resolve()),
        "source_state_sha256": dynamics.sha(source_state),
        "runs": {},
    }
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    try:
        def run_pair(key: str) -> tuple[str, dict]:
            rows = {}
            for engine in ("stock", "spiral"):
                rows[engine] = bench.run_arm(key, engine, 50000, 5000, ROOT / "runs")
            return key, rows

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(run_pair, key) for key in keys]
            for future in as_completed(futures):
                key, rows = future.result()
                state["runs"][key] = rows
                print(f"CONFIRM_PAIR_COMPLETE {key}", flush=True)

        gates = contract["gates"]
        pairs = []
        for index, key in enumerate(keys, 1):
            source_frame = Path(json.loads((STATIC / "state.json").read_text())
                                ["seed_runs"]["water"][f"seed-{index}"]["frame"])
            atoms, volume = dynamics.parse_gro(source_frame)
            stats = {
                engine: dynamics.run_stats(
                    key, engine, tpr_for(key, engine), ROOT / "runs" / key / engine,
                    atoms, volume, 501, duration_ps=100.0)
                for engine in ("stock", "spiral")
            }
            stock, spiral = stats["stock"], stats["spiral"]
            checks = {
                "stock_drift": abs(stock["conserved_energy_slope_kj_mol_ps_atom"])
                <= gates["absolute_conserved_energy_slope_kj_mol_ps_atom_max"],
                "spiral_drift": abs(spiral["conserved_energy_slope_kj_mol_ps_atom"])
                <= gates["absolute_conserved_energy_slope_kj_mol_ps_atom_max"],
                "drift_delta": abs(spiral["conserved_energy_slope_kj_mol_ps_atom"]
                                   - stock["conserved_energy_slope_kj_mol_ps_atom"])
                <= gates["candidate_baseline_slope_delta_kj_mol_ps_atom_max"],
                "temperature_mean_delta": abs(spiral["temperature_k"]["mean"]
                                              - stock["temperature_k"]["mean"])
                <= gates["candidate_baseline_temperature_mean_delta_k_max"],
                "temperature_standardized_delta": dynamics.standardized_delta(
                    spiral["temperature_k"], stock["temperature_k"], 1.0)
                <= gates["candidate_baseline_temperature_standardized_delta_max"],
                "potential_mean_delta": abs(spiral["potential_kj_mol_atom"]["mean"]
                                            - stock["potential_kj_mol_atom"]["mean"])
                <= gates["candidate_baseline_potential_mean_delta_kj_mol_atom_max"],
                "virial_standardized_delta": dynamics.standardized_delta(
                    spiral["virial_trace_density_kj_mol_nm3"],
                    stock["virial_trace_density_kj_mol_nm3"], 0.5)
                <= gates["candidate_baseline_virial_trace_density_per_seed_standardized_delta_max"],
            }
            pairs.append({"seed_index": index, "status": "PASS" if all(checks.values()) else "FAIL",
                          "checks": checks, "stock": stock, "spiral": spiral})

        stock_virial = statistics.fmean(
            pair["stock"]["virial_trace_density_kj_mol_nm3"]["mean"] for pair in pairs)
        spiral_virial = statistics.fmean(
            pair["spiral"]["virial_trace_density_kj_mol_nm3"]["mean"] for pair in pairs)
        target_delta = abs(spiral_virial - stock_virial)
        target_check = target_delta <= gates[
            "candidate_baseline_virial_trace_density_target_mean_delta_kj_mol_nm3_max"]
        passed = all(pair["status"] == "PASS" for pair in pairs) and target_check
        receipt = {
            "schema": "spiral.md.water-nvt-confirmatory-receipt/v1",
            "status": "WATER_NVT_CONFIRMATORY_PASS" if passed else "WATER_NVT_CONFIRMATORY_FAIL",
            "contract_sha256": dynamics.sha(CONTRACT),
            "source_state_sha256": dynamics.sha(source_state),
            "pairs": pairs,
            "target_virial_trace_density": {
                "stock_seed_mean_kj_mol_nm3": stock_virial,
                "spiral_seed_mean_kj_mol_nm3": spiral_virial,
                "absolute_delta_kj_mol_nm3": target_delta,
                "gate_max_kj_mol_nm3": gates[
                    "candidate_baseline_virial_trace_density_target_mean_delta_kj_mol_nm3_max"],
                "pass": target_check,
            },
            "claim_scope": "isolated water NVT short-window discrepancy only",
            "generality_status": "INSUFFICIENT_EVIDENCE",
        }
        receipt_path = ROOT / "water-nvt-confirmatory-receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        state.update({"status": receipt["status"], "receipt": str(receipt_path),
                      "receipt_sha256": dynamics.sha(receipt_path),
                      "completed_utc": datetime.now(timezone.utc).isoformat()})
        (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
        print(json.dumps({"status": state["status"], "virial_delta": target_delta,
                          "receipt_sha256": state["receipt_sha256"]}), flush=True)
        if not passed:
            raise RuntimeError("water NVT confirmatory gate failed")
    except Exception as error:
        state.update({"status": "FAILED", "error": repr(error),
                      "completed_utc": datetime.now(timezone.utc).isoformat()})
        (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
