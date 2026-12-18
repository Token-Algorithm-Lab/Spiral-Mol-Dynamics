#!/usr/bin/env python3
"""Run a prospective 500 ps, three-seed water NPT confirmation gate."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics

import benchmark_spiral_vs_stock_five_target_v1008 as bench
import run_spiral_md_crossclass_npt_dynamic_box_v1008 as npt


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
SOURCE = AUDIT / "water-dna-npt-paired-20261015-a"
ROOT = AUDIT / "water-npt-confirmatory-500ps-20261015-c"
CONTRACT = AUDIT / "spiral_md_water_npt_confirmatory_500ps_gate_20261015_v3.json"
CANDIDATE = Path(os.environ.get(
    "SPIRAL_WATER_CONFIRM_CANDIDATE",
    AUDIT / "spiral-md-npt-longrun-candidate-20261015-c",
))
ASSIGNMENTS = {1: {"gpu": 0, "cpu": 0}, 2: {"gpu": 1, "cpu": 1}, 3: {"gpu": 2, "cpu": 2}}


def summarize_run(key: str, engine: str, folder: Path, atoms: int, contract: dict) -> dict:
    energy = folder / "energy.xvg"
    npt.dynamics.invoke(
        [npt.STOCK, "energy", "-f", folder / "run.edr", "-o", energy, "-dp"],
        folder, folder / "energy-export.stdout",
        stdin="\n".join(npt.TERMS) + "\n0\n", timeout=180,
    )
    legends, rows = npt.dynamics.read_xvg(energy)
    columns = {npt.normalize(name): index for index, name in enumerate(legends)}
    if any(npt.normalize(term) not in columns for term in npt.TERMS):
        raise RuntimeError(f"energy terms mismatch: {legends}")
    expected = contract["production"]["expected_energy_samples"]
    duration = contract["production"]["duration_ps"]
    if len(rows) != expected or abs(rows[0][0]) > 1e-6 or abs(rows[-1][0] - duration) > 1e-5:
        raise RuntimeError(f"energy coverage mismatch: {key}/{engine}: {len(rows)}")

    def values(term: str) -> list[float]:
        index = columns[npt.normalize(term)] + 1
        return [row[index] for row in rows]

    def summary(series: list[float]) -> dict:
        if not all(map(math.isfinite, series)):
            raise RuntimeError(f"non-finite series: {key}/{engine}")
        return {"mean": statistics.fmean(series), "std": statistics.stdev(series),
                "min": min(series), "max": max(series)}

    times = [row[0] for row in rows]
    conserved = values("Conserved-En.")
    return {
        "target_key": key, "engine": engine, "samples": len(rows), "atoms": atoms,
        "time_ps": [times[0], times[-1]],
        "conserved_energy_slope_kj_mol_ps_atom": npt.dynamics.slope(times, conserved) / atoms,
        "potential_kj_mol_atom": summary([value / atoms for value in values("Potential")]),
        "temperature_k": summary(values("Temperature")),
        "pressure_bar": summary(values("Pressure")),
        "volume_nm3": summary(values("Volume")),
        "density_kg_m3": summary(values("Density")),
        "energy_sha256": npt.dynamics.sha(energy),
        "run_edr_sha256": npt.dynamics.sha(folder / "run.edr"),
        "run_log_sha256": npt.dynamics.sha(folder / "run.log"),
    }


def aggregate_summary(rows: list[dict], field: str) -> dict:
    return {
        "mean": statistics.fmean(row[field]["mean"] for row in rows),
        "rms_within_std": math.sqrt(statistics.fmean(row[field]["std"] ** 2 for row in rows)),
    }


def main() -> None:
    contract = json.loads(CONTRACT.read_text())
    if bench.sha256(SOURCE / "state.json") != contract["source_failed_state_sha256"]:
        raise RuntimeError("source failed-state identity changed")
    tprs = {}
    for seed in contract["seeds"]:
        for engine in ("stock", "spiral"):
            path = SOURCE / "inputs" / f"water-ready-seed-{seed}" / f"{engine}.tpr"
            if bench.sha256(path) != contract["tpr_sha256"][f"seed-{seed}"][engine]:
                raise RuntimeError(f"TPR identity changed: {seed}/{engine}")
            tprs[(f"water-confirm-seed-{seed}", engine)] = path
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
                raise RuntimeError(f"unexpected nstlist override: {value}")
            return
        original_option(command, key, value)

    bench.option = preserve_tpr_nstlist
    original_run_arm = bench.run_arm

    def run_arm_with_long_step_contract(*args, **kwargs):
        # The stable-runner spec is created inside run_arm, so update the source
        # template environment before each invocation.
        template_path = bench.TEMPLATES["spiral"]
        template = json.loads(template_path.read_text())
        template["environment"]["SPIRAL_GPU_BENCHMARK_STEPS"] = "250000"
        long_template = ROOT / "spiral-250000-template.json"
        if not long_template.exists():
            long_template.write_text(json.dumps(template, indent=2) + "\n")
        bench.TEMPLATES["spiral"] = long_template
        return original_run_arm(*args, **kwargs)

    bench.run_arm = run_arm_with_long_step_contract
    bench.ASSIGNMENTS = {f"water-confirm-seed-{seed}": ASSIGNMENTS[seed]
                         for seed in contract["seeds"]}
    bench.tpr_for = lambda key, engine: tprs[(key, engine)]
    ROOT.mkdir(exist_ok=False)
    state = {
        "schema": "spiral.md.water-npt-confirmatory/v1", "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": bench.sha256(CONTRACT),
        "executor_sha256": bench.sha256(Path(__file__).resolve()), "pairs": {},
    }
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    state["canary"] = bench.run_arm(
        "water-confirm-seed-1", "spiral", 100, 10, ROOT / "canary")
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print("WATER_CONFIRMATORY_CANARY_PASS", flush=True)

    def run_pair(seed: int) -> tuple[str, dict]:
        key = f"water-confirm-seed-{seed}"
        runtime = {engine: bench.run_arm(
            key, engine, contract["production"]["steps"], 25000, ROOT / "production-runs")
                   for engine in ("stock", "spiral")}
        frame = AUDIT / "water-dna-npt-readiness-20261015-a/runs" / f"water-seed-{seed}/run.part0002.gro"
        atoms, _ = npt.dynamics.parse_gro(frame)
        stats = {engine: summarize_run(
            key, engine, ROOT / "production-runs" / key / engine, atoms, contract)
                 for engine in ("stock", "spiral")}
        checks = {
            engine: abs(stats[engine]["conserved_energy_slope_kj_mol_ps_atom"])
            <= contract["gates"]["per_run_absolute_conserved_energy_slope_kj_mol_ps_atom_max"]
            for engine in ("stock", "spiral")
        }
        return key, {"seed": seed, "runtime": runtime, **stats, "stability_checks": checks,
                     "status": "PASS" if all(checks.values()) else "FAIL"}

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run_pair, seed) for seed in contract["seeds"]]
        for future in as_completed(futures):
            key, pair = future.result()
            state["pairs"][key] = pair
            (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
            print(f"CONFIRMATORY_PAIR_COMPLETE {key} {pair['status']}", flush=True)

    ordered = [state["pairs"][f"water-confirm-seed-{seed}"] for seed in contract["seeds"]]
    stock = [pair["stock"] for pair in ordered]
    spiral = [pair["spiral"] for pair in ordered]
    fields = ("temperature_k", "potential_kj_mol_atom", "density_kg_m3", "volume_nm3", "pressure_bar")
    summaries = {engine: {field: aggregate_summary(rows, field) for field in fields}
                 for engine, rows in (("stock", stock), ("spiral", spiral))}
    gates = contract["gates"]
    rel = lambda a, b: abs(a - b) / abs(a)
    standardized = lambda field: abs(
        summaries["spiral"][field]["mean"] - summaries["stock"][field]["mean"]
    ) / math.sqrt(
        summaries["spiral"][field]["rms_within_std"] ** 2
        + summaries["stock"][field]["rms_within_std"] ** 2
    )
    stock_slope = statistics.fmean(row["conserved_energy_slope_kj_mol_ps_atom"] for row in stock)
    spiral_slope = statistics.fmean(row["conserved_energy_slope_kj_mol_ps_atom"] for row in spiral)
    checks = {
        "all_runs_absolutely_stable": all(pair["status"] == "PASS" for pair in ordered),
        "mean_slope_delta": abs(spiral_slope - stock_slope)
        <= gates["three_seed_mean_slope_delta_kj_mol_ps_atom_max"],
        "temperature_mean_delta": abs(summaries["spiral"]["temperature_k"]["mean"]
                                      - summaries["stock"]["temperature_k"]["mean"])
        <= gates["three_seed_temperature_mean_delta_k_max"],
        "temperature_standardized_delta": standardized("temperature_k")
        <= gates["three_seed_temperature_standardized_delta_max"],
        "potential_mean_delta": abs(summaries["spiral"]["potential_kj_mol_atom"]["mean"]
                                    - summaries["stock"]["potential_kj_mol_atom"]["mean"])
        <= gates["three_seed_potential_mean_delta_kj_mol_atom_max"],
        "density_relative_mean_delta": rel(summaries["stock"]["density_kg_m3"]["mean"],
                                           summaries["spiral"]["density_kg_m3"]["mean"])
        <= gates["three_seed_density_relative_mean_delta_max"],
        "volume_relative_mean_delta": rel(summaries["stock"]["volume_nm3"]["mean"],
                                          summaries["spiral"]["volume_nm3"]["mean"])
        <= gates["three_seed_volume_relative_mean_delta_max"],
        "pressure_standardized_delta": standardized("pressure_bar")
        <= gates["three_seed_pressure_standardized_delta_max"],
        "stock_pressure_target": abs(summaries["stock"]["pressure_bar"]["mean"] - 1.0)
        <= gates["three_seed_pressure_target_delta_bar_max"],
        "spiral_pressure_target": abs(summaries["spiral"]["pressure_bar"]["mean"] - 1.0)
        <= gates["three_seed_pressure_target_delta_bar_max"],
        "pressure_pair_delta": abs(summaries["spiral"]["pressure_bar"]["mean"]
                                   - summaries["stock"]["pressure_bar"]["mean"])
        <= gates["three_seed_candidate_baseline_pressure_delta_bar_max"],
    }
    state.update({
        "aggregate": {"summaries": summaries, "stock_mean_slope": stock_slope,
                      "spiral_mean_slope": spiral_slope, "checks": checks},
        "status": contract["decision"]["pass"] if all(checks.values())
        else contract["decision"]["fail"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print(state["status"], flush=True)


if __name__ == "__main__":
    main()
