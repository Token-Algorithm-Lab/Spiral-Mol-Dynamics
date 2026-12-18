#!/usr/bin/env python3
"""Run the frozen cross-class NPT dynamic-box gate on V100-8."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess

import benchmark_spiral_vs_stock_five_target_v1008 as bench
import run_spiral_md_crossclass_short_dynamics_v1008 as dynamics
from screen_spiral_md_crossclass_v1008 import CASES


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
ROOT = Path(os.environ.get(
    "SPIRAL_NPT_ROOT", AUDIT / "crossclass-npt-dynamic-box-20261015-a"))
SOURCE = AUDIT / "crossclass-multiframe-20261015-b"
CONTRACT = AUDIT / "spiral_md_crossclass_npt_dynamic_box_gate_20261015.json"
STOCK = bench.STOCK_RUNTIME / "bin/gmx"
CANDIDATE_ROOT = os.environ.get("SPIRAL_NPT_CANDIDATE_ROOT")
GPU_GROUPS = {
    ("water", 1): (0, 0), ("water", 2): (0, 0), ("water", 3): (0, 0),
    ("dna", 1): (1, 1), ("dna", 2): (2, 2), ("dna", 3): (3, 3),
    ("membrane", 1): (4, 20), ("membrane", 2): (5, 21), ("membrane", 3): (6, 22),
}
TERMS = ("Potential", "Conserved-En.", "Temperature", "Pressure", "Volume", "Density")


def mdp_text(case: str, engine: str) -> str:
    pme = {"stock": (4, 0.04, "1e-6"), "spiral": (6, 0.16, "1e-5")}[engine]
    if case == "membrane":
        coupling = "semiisotropic"
        ref_p = "1.0 1.0"
        compressibility = "4.5e-5 4.5e-5"
    else:
        coupling = "isotropic"
        ref_p = "1.0"
        compressibility = "4.5e-5"
    return f"""integrator = md
dt = 0.002
nsteps = 50000
continuation = yes
gen-vel = no
cutoff-scheme = Verlet
nstlist = 100
rlist = 1.1
verlet-buffer-tolerance = -1
pbc = xyz
coulombtype = PME
rcoulomb = 1.0
vdwtype = Cut-off
rvdw = 1.0
DispCorr = EnerPres
pme-order = {pme[0]}
fourierspacing = {pme[1]}
ewald-rtol = {pme[2]}
constraints = h-bonds
constraint-algorithm = lincs
lincs-iter = 1
lincs-order = 4
tcoupl = v-rescale
tc-grps = System
tau-t = 0.1
ref-t = 300
pcoupl = C-rescale
pcoupltype = {coupling}
tau-p = 5.0
ref-p = {ref_p}
compressibility = {compressibility}
nstpcouple = 10
comm-mode = none
nstcomm = 0
nstlog = 100
nstcalcenergy = 100
nstenergy = 100
nstxout = 0
nstvout = 0
nstfout = 0
nstxout-compressed = 0
"""


def prepare_tpr(case: str, engine: str, frame: Path, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    mdp = folder / f"{engine}.mdp"
    mdp.write_text(mdp_text(case, engine))
    tpr = folder / f"{engine}.tpr"
    prepared = CASES[case]["prepared"]
    expected_warnings = 2 if case == "membrane" else 1
    command = [STOCK, "grompp", "-f", mdp, "-c", frame,
               "-p", prepared / "topol.top", "-o", tpr,
               "-maxwarn", str(expected_warnings)]
    output = dynamics.invoke(command, prepared, folder / f"{engine}-grompp.stdout", timeout=180)
    warnings = output.count("WARNING ")
    com_warning = "You are not using center of mass motion removal" in output
    if case == "membrane":
        charge = re.findall(r"System has non-zero total charge:\s*([-+\d.eE]+)", output)
        valid = (warnings == expected_warnings and com_warning and len(charge) == 1
                 and abs(float(charge[0])) < 1e-3
                 and "You are using Ewald electrostatics in a system with net charge" in output)
    else:
        valid = warnings == expected_warnings and com_warning
    if not valid:
        raise RuntimeError(f"unexpected grompp warnings: {case}/{engine}: {warnings}")
    return tpr


def normalize(name: str) -> str:
    return " ".join(name.replace("-", " ").replace(".", "").lower().split())


def run_stats(key: str, engine: str, folder: Path, atoms: int) -> dict:
    energy = folder / "energy.xvg"
    dynamics.invoke([STOCK, "energy", "-f", folder / "run.edr", "-o", energy, "-dp"],
                    folder, folder / "energy-export.stdout",
                    stdin="\n".join(TERMS) + "\n0\n", timeout=180)
    legends, rows = dynamics.read_xvg(energy)
    columns = {normalize(name): index for index, name in enumerate(legends)}
    if any(normalize(term) not in columns for term in TERMS):
        raise RuntimeError(f"energy terms mismatch: {legends}")
    if len(rows) != 501 or abs(rows[0][0]) > 1e-6 or abs(rows[-1][0] - 100) > 1e-5:
        raise RuntimeError(f"energy sample coverage mismatch: {key}/{engine}: {len(rows)}")

    def values(term: str) -> list[float]:
        index = columns[normalize(term)] + 1
        return [row[index] for row in rows]

    def summary(series: list[float]) -> dict:
        if not all(map(math.isfinite, series)):
            raise RuntimeError(f"non-finite series: {key}/{engine}")
        return {"mean": statistics.fmean(series), "std": statistics.stdev(series),
                "min": min(series), "max": max(series)}

    times = [row[0] for row in rows]
    conserved = values("Conserved-En.")
    volume = values("Volume")
    density = values("Density")
    if min(volume) <= 0 or min(density) <= 0:
        raise RuntimeError(f"non-positive NPT observable: {key}/{engine}")
    return {
        "target_key": key, "engine": engine, "samples": len(rows),
        "time_ps": [times[0], times[-1]], "atoms": atoms,
        "conserved_energy_slope_kj_mol_ps_atom": dynamics.slope(times, conserved) / atoms,
        "conserved_energy_endpoint_delta_kj_mol_atom": (conserved[-1] - conserved[0]) / atoms,
        "potential_kj_mol_atom": summary([value / atoms for value in values("Potential")]),
        "temperature_k": summary(values("Temperature")),
        "pressure_bar": summary(values("Pressure")),
        "volume_nm3": summary(volume),
        "density_kg_m3": summary(density),
        "energy_sha256": dynamics.sha(energy),
        "run_edr_sha256": dynamics.sha(folder / "run.edr"),
        "run_log_sha256": dynamics.sha(folder / "run.log"),
    }


def relative_mean_delta(stock: dict, spiral: dict) -> float:
    return abs(spiral["mean"] - stock["mean"]) / abs(stock["mean"])


def score_pair(stock: dict, spiral: dict, gates: dict) -> dict:
    drift_delta = abs(spiral["conserved_energy_slope_kj_mol_ps_atom"]
                      - stock["conserved_energy_slope_kj_mol_ps_atom"])
    checks = {
        "stock_drift": abs(stock["conserved_energy_slope_kj_mol_ps_atom"])
        <= gates["absolute_conserved_energy_slope_kj_mol_ps_atom_max"],
        "spiral_drift": abs(spiral["conserved_energy_slope_kj_mol_ps_atom"])
        <= gates["absolute_conserved_energy_slope_kj_mol_ps_atom_max"],
        "drift_delta": drift_delta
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
        "density_relative_mean_delta": relative_mean_delta(
            stock["density_kg_m3"], spiral["density_kg_m3"])
        <= gates["candidate_baseline_density_relative_mean_delta_max"],
        "volume_relative_mean_delta": relative_mean_delta(
            stock["volume_nm3"], spiral["volume_nm3"])
        <= gates["candidate_baseline_volume_relative_mean_delta_max"],
        "pressure_standardized_delta": dynamics.standardized_delta(
            spiral["pressure_bar"], stock["pressure_bar"], 1.0)
        <= gates["candidate_baseline_pressure_standardized_delta_max"],
    }
    metrics = {
        "drift_delta_kj_mol_ps_atom": drift_delta,
        "temperature_mean_delta_k": abs(spiral["temperature_k"]["mean"]
                                        - stock["temperature_k"]["mean"]),
        "potential_mean_delta_kj_mol_atom": abs(spiral["potential_kj_mol_atom"]["mean"]
                                              - stock["potential_kj_mol_atom"]["mean"]),
        "density_relative_mean_delta": relative_mean_delta(
            stock["density_kg_m3"], spiral["density_kg_m3"]),
        "volume_relative_mean_delta": relative_mean_delta(
            stock["volume_nm3"], spiral["volume_nm3"]),
        "pressure_standardized_delta": dynamics.standardized_delta(
            spiral["pressure_bar"], stock["pressure_bar"], 1.0),
    }
    return {"status": "PASS" if all(checks.values()) else "FAIL",
            "checks": checks, "metrics": metrics, "stock": stock, "spiral": spiral}


def main() -> None:
    contract = json.loads(CONTRACT.read_text())
    source_state = json.loads((SOURCE / "state.json").read_text())
    source_receipt = SOURCE / "audit-receipt.json"
    if dynamics.sha(source_receipt) != contract["source_static_receipt_sha256"]:
        raise RuntimeError("source static receipt identity changed")
    bench.preflight()
    if CANDIDATE_ROOT:
        bench.CANDIDATE = Path(CANDIDATE_ROOT)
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
        "schema": "spiral.md.crossclass-npt-dynamic-box/v1", "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": dynamics.sha(CONTRACT),
        "executor_sha256": dynamics.sha(Path(__file__).resolve()),
        "source_receipt_sha256": dynamics.sha(source_receipt),
        "equilibration_runs": {}, "production_runs": {}, "target_receipts": {},
    }
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    tprs: dict[tuple[str, str], Path] = {}
    assignments: dict[str, dict[str, int]] = {}

    def configure(key: str, case: str, index: int) -> None:
        gpu, cpu = GPU_GROUPS[(case, index)]
        assignments[key] = {"gpu": gpu, "cpu": cpu}

    bench.ASSIGNMENTS = assignments
    bench.tpr_for = lambda key, engine: tprs[(key, engine)]

    def source_frame(case: str, index: int) -> Path:
        return Path(source_state["seed_runs"][case][f"seed-{index}"]["frame"])

    def run_equilibration(case: str, index: int) -> tuple[str, dict]:
        key = f"{case}-seed-{index}-npt-eq"
        configure(key, case, index)
        tprs[(key, "stock")] = prepare_tpr(
            case, "stock", source_frame(case, index), ROOT / "inputs" / key)
        row = bench.run_arm(key, "stock", 50000, 5000, ROOT / "equilibration-runs")
        return key, row

    def prepare_and_run_pair(case: str, index: int) -> tuple[str, dict, dict]:
        eq_key = f"{case}-seed-{index}-npt-eq"
        key = f"{case}-seed-{index}-npt"
        configure(key, case, index)
        frame = ROOT / "equilibration-runs" / eq_key / "stock" / "run.gro"
        for engine in ("stock", "spiral"):
            tprs[(key, engine)] = prepare_tpr(
                case, engine, frame, ROOT / "inputs" / key)
        rows = {engine: bench.run_arm(key, engine, 50000, 5000, ROOT / "production-runs")
                for engine in ("stock", "spiral")}
        atoms, _ = dynamics.parse_gro(frame)
        stats = {engine: run_stats(
            key, engine, ROOT / "production-runs" / key / engine, atoms)
                 for engine in ("stock", "spiral")}
        return key, rows, score_pair(stats["stock"], stats["spiral"], contract["gates"])

    try:
        eq_key, eq_row = run_equilibration("water", 1)
        state["equilibration_runs"][eq_key] = eq_row
        key, rows, score = prepare_and_run_pair("water", 1)
        state["production_runs"][key] = rows
        state["canary"] = score
        (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
        if score["status"] != "PASS":
            raise RuntimeError("water seed-1 NPT canary failed the frozen gate")
        print("NPT_DYNAMIC_BOX_CANARY_PASS", flush=True)

        groups = [
            [("water", 2), ("water", 3)],
            [("dna", 1)], [("dna", 2)], [("dna", 3)],
            [("membrane", 1)], [("membrane", 2)], [("membrane", 3)],
        ]

        def run_eq_group(group: list[tuple[str, int]]) -> list[tuple[str, dict]]:
            return [run_equilibration(case, index) for case, index in group]

        with ThreadPoolExecutor(max_workers=7) as pool:
            for future in as_completed([pool.submit(run_eq_group, group) for group in groups]):
                for done_key, row in future.result():
                    state["equilibration_runs"][done_key] = row
                    print(f"NPT_EQ_COMPLETE {done_key}", flush=True)

        pairs = {key: score}

        def run_pair_group(group: list[tuple[str, int]]) -> list[tuple[str, dict, dict]]:
            return [prepare_and_run_pair(case, index) for case, index in group]

        with ThreadPoolExecutor(max_workers=7) as pool:
            for future in as_completed([pool.submit(run_pair_group, group) for group in groups]):
                for done_key, rows, done_score in future.result():
                    state["production_runs"][done_key] = rows
                    pairs[done_key] = done_score
                    print(f"NPT_PAIR_COMPLETE {done_key}", flush=True)

        all_pass = True
        for case in CASES:
            case_pairs = []
            for index in (1, 2, 3):
                key = f"{case}-seed-{index}-npt"
                pair = dict(pairs[key])
                pair["seed_index"] = index
                case_pairs.append(pair)
            stock_pressure = statistics.fmean(
                pair["stock"]["pressure_bar"]["mean"] for pair in case_pairs)
            spiral_pressure = statistics.fmean(
                pair["spiral"]["pressure_bar"]["mean"] for pair in case_pairs)
            pressure_delta = abs(spiral_pressure - stock_pressure)
            pressure_pass = pressure_delta <= contract["gates"][
                "candidate_baseline_pressure_target_mean_delta_bar_max"]
            passed = all(pair["status"] == "PASS" for pair in case_pairs) and pressure_pass
            receipt = {
                "schema": "spiral.md.crossclass-npt-target/v1", "target_id": case,
                "status": "PASS" if passed else "FAIL",
                "contract_sha256": dynamics.sha(CONTRACT), "pairs": case_pairs,
                "target_pressure": {
                    "stock_seed_mean_bar": stock_pressure,
                    "spiral_seed_mean_bar": spiral_pressure,
                    "absolute_delta_bar": pressure_delta,
                    "gate_max_bar": contract["gates"][
                        "candidate_baseline_pressure_target_mean_delta_bar_max"],
                    "pass": pressure_pass,
                },
            }
            path = ROOT / f"{case}-npt-dynamic-box-receipt.json"
            path.write_text(json.dumps(receipt, indent=2) + "\n")
            state["target_receipts"][case] = {
                "status": receipt["status"], "path": str(path),
                "sha256": dynamics.sha(path)}
            all_pass &= passed

        state.update({
            "status": "NPT_DYNAMIC_BOX_PASS" if all_pass else "NPT_DYNAMIC_BOX_FAIL",
            "generality_status": "INSUFFICIENT_EVIDENCE",
            "generality_reason": "100 ps dynamic-box engineering coverage from branched source states is not converged NPT sampling.",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        })
        (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
        print(json.dumps({"status": state["status"],
                          "targets": state["target_receipts"]}), flush=True)
        if not all_pass:
            raise RuntimeError("one or more NPT dynamic-box targets failed")
    except Exception as error:
        state.update({"status": "FAILED", "error": repr(error),
                      "completed_utc": datetime.now(timezone.utc).isoformat()})
        (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
