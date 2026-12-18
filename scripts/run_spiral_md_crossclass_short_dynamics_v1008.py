#!/usr/bin/env python3
"""Run the frozen cross-class NVE/NVT short-dynamics gate on V100-8."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess

import benchmark_spiral_vs_stock_five_target_v1008 as bench
from screen_spiral_md_crossclass_v1008 import CASES


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
ROOT = Path(os.environ.get("SPIRAL_DYNAMICS_ROOT", AUDIT / "crossclass-short-dynamics-20261015-a"))
SOURCE = AUDIT / "crossclass-multiframe-20261015-b"
CONTRACT = AUDIT / "spiral_md_crossclass_short_dynamics_gate_20261015.json"
STOCK = bench.STOCK_RUNTIME / "bin/gmx"
SEEDS = (1847, 2911, 4073)
GPU_GROUPS = {
    ("water", 1): (0, 0), ("water", 2): (0, 0), ("water", 3): (0, 0),
    ("dna", 1): (1, 1), ("dna", 2): (2, 2), ("dna", 3): (3, 3),
    ("membrane", 1): (4, 20), ("membrane", 2): (5, 21), ("membrane", 3): (6, 22),
}
TERMS = ("Potential", "Kinetic-En.", "Total-Energy", "Conserved-En.", "Temperature",
         "Vir-XX", "Vir-XY", "Vir-XZ", "Vir-YX", "Vir-YY", "Vir-YZ",
         "Vir-ZX", "Vir-ZY", "Vir-ZZ")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def invoke(command: list[str | Path], cwd: Path, log: Path, *, stdin: str | None = None,
           timeout: int = 600) -> str:
    completed = subprocess.run(list(map(str, command)), cwd=cwd, input=stdin, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               timeout=timeout)
    log.write_text(completed.stdout)
    if completed.returncode:
        raise RuntimeError(f"command rc={completed.returncode}: {completed.stdout[-1500:]}")
    return completed.stdout


def mdp_text(ensemble: str, engine: str, seed: int) -> str:
    pme = {"stock": (4, 0.04, "1e-6"), "spiral": (6, 0.16, "1e-5")}[engine]
    thermostat = (
        "tcoupl = no\n"
        if ensemble == "nve" else
        f"tcoupl = v-rescale\ntc-grps = System\ntau-t = 0.1\nref-t = 300\nld-seed = {seed}\n"
    )
    return f"""integrator = md
dt = 0.002
nsteps = 5000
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
{thermostat}pcoupl = no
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


def prepare_tpr(case: str, index: int, ensemble: str, engine: str, frame: Path,
                folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    mdp = folder / f"{engine}.mdp"
    mdp.write_text(mdp_text(ensemble, engine, SEEDS[index - 1]))
    tpr = folder / f"{engine}.tpr"
    prepared = CASES[case]["prepared"]
    command = [STOCK, "grompp", "-f", mdp, "-c", frame, "-p", prepared / "topol.top",
               "-o", tpr]
    expected_warnings = 2 if case == "membrane" else 1
    command += ["-maxwarn", str(expected_warnings)]
    output = invoke(command, prepared, folder / f"{engine}-grompp.stdout", timeout=180)
    warnings = output.count("WARNING ")
    com_warning = "You are not using center of mass motion removal" in output
    if case == "membrane":
        charge = re.findall(r"System has non-zero total charge:\s*([-+\d.eE]+)", output)
        if (warnings != expected_warnings or not com_warning or len(charge) != 1 or
                abs(float(charge[0])) >= 1e-3 or
                "You are using Ewald electrostatics in a system with net charge" not in output):
            raise RuntimeError(f"unexpected membrane warning: {charge}, {warnings}")
    elif warnings != expected_warnings or not com_warning:
        raise RuntimeError(f"unexpected grompp warning: {case}/seed-{index}/{ensemble}/{engine}")
    return tpr


def parse_gro(path: Path) -> tuple[int, float]:
    lines = path.read_text().splitlines()
    atoms = int(lines[1])
    box = list(map(float, lines[-1].split()))
    if len(box) == 3:
        volume = math.prod(box)
    elif len(box) == 9:
        xx, yy, zz, xy, xz, yx, yz, zx, zy = box
        volume = abs(xx * (yy * zz - yz * zy) - xy * (yx * zz - yz * zx)
                     + xz * (yx * zy - yy * zx))
    else:
        raise RuntimeError(f"unsupported GRO box: {box}")
    return atoms, volume


def read_xvg(path: Path) -> tuple[list[str], list[list[float]]]:
    text = path.read_text()
    legends = [value for _, value in sorted(
        ((int(index), value) for index, value in re.findall(
            r'@\s+s(\d+)\s+legend\s+"([^"]+)"', text)), key=lambda row: row[0])]
    rows = [[float(value) for value in line.split()] for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "@"))]
    if not rows or any(len(row) != len(legends) + 1 or not all(map(math.isfinite, row))
                       for row in rows):
        raise RuntimeError(f"invalid XVG: {path}")
    return legends, rows


def slope(times: list[float], values: list[float]) -> float:
    mean_t, mean_v = statistics.fmean(times), statistics.fmean(values)
    return math.fsum((t - mean_t) * (v - mean_v) for t, v in zip(times, values)) / math.fsum(
        (t - mean_t) ** 2 for t in times)


def run_stats(target: str, engine: str, tpr: Path, run_folder: Path,
              atoms: int, volume: float, expected_samples: int,
              duration_ps: float = 10.0) -> dict:
    energy = run_folder / "energy.xvg"
    ensemble = target.rsplit("-", 1)[-1]
    terms = tuple(term for term in TERMS if ensemble != "nve" or term != "Conserved-En.")
    invoke([STOCK, "energy", "-f", run_folder / "run.edr", "-o", energy, "-dp"],
           run_folder, run_folder / "energy-export.stdout",
           stdin="\n".join(terms) + "\n0\n", timeout=180)
    legends, rows = read_xvg(energy)
    normalized = {name.replace("-", " ").replace(".", "").lower(): i
                  for i, name in enumerate(legends)}
    expected = [name.replace("-", " ").replace(".", "").lower() for name in terms]
    if any(name not in normalized for name in expected):
        raise RuntimeError(f"energy terms mismatch: {legends}")
    if (len(rows) != expected_samples or abs(rows[0][0]) > 1e-6
            or abs(rows[-1][0] - duration_ps) > 1e-5):
        raise RuntimeError(f"energy sample coverage mismatch: {target}/{engine}: {len(rows)}")
    def values(term: str) -> list[float]:
        key = term.replace("-", " ").replace(".", "").lower()
        return [row[normalized[key] + 1] for row in rows]
    times = [row[0] for row in rows]
    potential = values("Potential")
    total = values("Total-Energy")
    conserved = total if ensemble == "nve" else values("Conserved-En.")
    temperature = values("Temperature")
    virial_trace = [sum(items) / volume for items in zip(
        values("Vir-XX"), values("Vir-YY"), values("Vir-ZZ"))]
    def summary(series: list[float]) -> dict:
        return {"mean": statistics.fmean(series),
                "std": statistics.stdev(series) if len(series) > 1 else 0.0,
                "min": min(series), "max": max(series)}
    invariant = conserved
    result = {
        "target_key": target, "engine": engine, "samples": len(rows),
        "time_ps": [times[0], times[-1]], "atoms": atoms, "volume_nm3": volume,
        "conserved_quantity": "Total Energy" if ensemble == "nve" else "Conserved En.",
        "conserved_energy_slope_kj_mol_ps_atom": slope(times, invariant) / atoms,
        "conserved_energy_endpoint_delta_kj_mol_atom": (invariant[-1] - invariant[0]) / atoms,
        "total_energy_slope_kj_mol_ps_atom": slope(times, total) / atoms,
        "potential_kj_mol_atom": summary([value / atoms for value in potential]),
        "temperature_k": summary(temperature),
        "virial_trace_density_kj_mol_nm3": summary(virial_trace),
        "energy_sha256": sha(energy), "run_edr_sha256": sha(run_folder / "run.edr"),
        "run_log_sha256": sha(run_folder / "run.log"),
    }
    return result


def standardized_delta(left: dict, right: dict, floor: float) -> float:
    pooled = math.sqrt((left["std"] ** 2 + right["std"] ** 2) / 2)
    return abs(left["mean"] - right["mean"]) / max(pooled, floor)


def score_pair(stock: dict, spiral: dict, gates: dict) -> dict:
    temperature_delta = abs(spiral["temperature_k"]["mean"] - stock["temperature_k"]["mean"])
    potential_delta = abs(spiral["potential_kj_mol_atom"]["mean"]
                          - stock["potential_kj_mol_atom"]["mean"])
    virial_delta = abs(spiral["virial_trace_density_kj_mol_nm3"]["mean"]
                       - stock["virial_trace_density_kj_mol_nm3"]["mean"])
    drift_delta = abs(spiral["conserved_energy_slope_kj_mol_ps_atom"]
                      - stock["conserved_energy_slope_kj_mol_ps_atom"])
    checks = {
        "stock_drift": abs(stock["conserved_energy_slope_kj_mol_ps_atom"])
        <= gates["absolute_conserved_energy_slope_kj_mol_ps_atom_max"],
        "spiral_drift": abs(spiral["conserved_energy_slope_kj_mol_ps_atom"])
        <= gates["absolute_conserved_energy_slope_kj_mol_ps_atom_max"],
        "drift_delta": drift_delta
        <= gates["candidate_baseline_slope_delta_kj_mol_ps_atom_max"],
        "temperature_range": min(stock["temperature_k"]["min"], spiral["temperature_k"]["min"])
        >= gates["temperature_all_samples_min_k"]
        and max(stock["temperature_k"]["max"], spiral["temperature_k"]["max"])
        <= gates["temperature_all_samples_max_k"],
        "temperature_mean_delta": temperature_delta
        <= gates["candidate_baseline_temperature_mean_delta_k_max"],
        "temperature_standardized_delta": standardized_delta(
            spiral["temperature_k"], stock["temperature_k"], 1.0)
        <= gates["candidate_baseline_temperature_standardized_delta_max"],
        "potential_mean_delta": potential_delta
        <= gates["candidate_baseline_potential_mean_delta_kj_mol_atom_max"],
        "virial_mean_delta": virial_delta
        <= gates["candidate_baseline_virial_trace_density_mean_delta_kj_mol_nm3_max"],
        "virial_standardized_delta": standardized_delta(
            spiral["virial_trace_density_kj_mol_nm3"],
            stock["virial_trace_density_kj_mol_nm3"], 0.5)
        <= gates["candidate_baseline_virial_trace_density_standardized_delta_max"],
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
        "metrics": {"drift_delta_kj_mol_ps_atom": drift_delta,
                    "temperature_mean_delta_k": temperature_delta,
                    "temperature_standardized_delta": standardized_delta(
                        spiral["temperature_k"], stock["temperature_k"], 1.0),
                    "potential_mean_delta_kj_mol_atom": potential_delta,
                    "virial_trace_density_mean_delta_kj_mol_nm3": virial_delta,
                    "virial_trace_density_standardized_delta": standardized_delta(
                        spiral["virial_trace_density_kj_mol_nm3"],
                        stock["virial_trace_density_kj_mol_nm3"], 0.5)},
        "stock": stock, "spiral": spiral,
    }


def main() -> None:
    # This audit freezes nstlist in each TPR. The throughput helper normally adds
    # the same value on the mdrun CLI, which GROMACS rejects for fixed-rlist TPRs.
    benchmark_option = bench.option

    def preserve_tpr_nstlist(command: list[str], key: str, value: str) -> None:
        if key == "-nstlist":
            if value != "100":
                raise RuntimeError(f"unexpected helper nstlist override: {value}")
            return
        benchmark_option(command, key, value)

    bench.option = preserve_tpr_nstlist
    contract = json.loads(CONTRACT.read_text())
    source_receipt = SOURCE / "audit-receipt.json"
    source_state = json.loads((SOURCE / "state.json").read_text())
    if sha(source_receipt) != contract["source_static_receipt_sha256"]:
        raise RuntimeError("source static receipt identity changed")
    ROOT.mkdir(exist_ok=False)
    state = {"schema": "spiral.md.crossclass-short-dynamics/v1", "status": "RUNNING",
             "created_utc": datetime.now(timezone.utc).isoformat(),
             "contract_sha256": sha(CONTRACT), "source_receipt_sha256": sha(source_receipt),
             "runs": {}, "pairs": {}}
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    try:
        tprs: dict[tuple[str, str], Path] = {}
        assignments: dict[str, dict[str, int]] = {}
        metadata: dict[str, dict] = {}
        for case in CASES:
            for index, _seed in enumerate(SEEDS, 1):
                source_row = source_state["seed_runs"][case][f"seed-{index}"]
                frame = Path(source_row["frame"])
                if sha(frame) != source_row["frame_sha256"]:
                    raise RuntimeError(f"source frame changed: {case}/seed-{index}")
                atoms, volume = parse_gro(frame)
                for ensemble in ("nve", "nvt"):
                    key = f"{case}-seed-{index}-{ensemble}"
                    folder = ROOT / "inputs" / key
                    for engine in ("stock", "spiral"):
                        tprs[(key, engine)] = prepare_tpr(case, index, ensemble, engine, frame, folder)
                    gpu, cpu = GPU_GROUPS[(case, index)]
                    assignments[key] = {"gpu": gpu, "cpu": cpu}
                    metadata[key] = {"case": case, "seed_index": index, "ensemble": ensemble,
                                     "frame": str(frame), "frame_sha256": sha(frame),
                                     "atoms": atoms, "volume_nm3": volume}
        bench.TPR_HASHES = {key: (sha(tprs[(key, "stock")]), sha(tprs[(key, "spiral")]))
                            for key in assignments}
        bench.ASSIGNMENTS = assignments
        bench.tpr_for = lambda target, engine: tprs[(target, engine)]
        bench.preflight()

        def execute_pair(key: str) -> tuple[str, dict]:
            rows = {}
            for engine in ("stock", "spiral"):
                rows[engine] = bench.run_arm(key, engine, 5000, 500, ROOT / "runs")
            return key, rows

        canary_key = "water-seed-1-nve"
        key, rows = execute_pair(canary_key)
        state["runs"][key] = rows
        canary_stats = {engine: run_stats(key, engine, tprs[(key, engine)],
                        ROOT / "runs" / key / engine, metadata[key]["atoms"],
                        metadata[key]["volume_nm3"],
                        contract["gates"]["required_samples_per_run"])
                        for engine in ("stock", "spiral")}
        state["canary"] = {"status": "PASS", "target_key": key, "stats": canary_stats}
        (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
        print("DYNAMICS_CANARY_PASS", flush=True)

        groups: list[list[str]] = []
        groups.append([f"water-seed-{index}-{ensemble}" for index in range(1, 4)
                       for ensemble in ("nve", "nvt")
                       if f"water-seed-{index}-{ensemble}" != canary_key])
        for case in ("dna", "membrane"):
            for index in range(1, 4):
                groups.append([f"{case}-seed-{index}-nve", f"{case}-seed-{index}-nvt"])

        def execute_group(keys: list[str]) -> list[tuple[str, dict]]:
            return [execute_pair(item) for item in keys]

        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            futures = {pool.submit(execute_group, group): group for group in groups}
            for future in as_completed(futures):
                for item_key, item_rows in future.result():
                    state["runs"][item_key] = item_rows
                    print(f"DYNAMICS_PAIR_COMPLETE {item_key}", flush=True)
                (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")

        stats: dict[str, dict] = {canary_key: canary_stats}
        for key in sorted(assignments):
            if key == canary_key:
                continue
            stats[key] = {engine: run_stats(key, engine, tprs[(key, engine)],
                          ROOT / "runs" / key / engine, metadata[key]["atoms"],
                          metadata[key]["volume_nm3"],
                          contract["gates"]["required_samples_per_run"])
                          for engine in ("stock", "spiral")}
        target_receipts = {}
        for case in CASES:
            receipt = {"schema": "spiral.md.short-dynamics-target/v1", "target_id": case,
                       "contract_sha256": sha(CONTRACT), "pairs": [], "status": "PASS"}
            for index in range(1, 4):
                for ensemble in ("nve", "nvt"):
                    key = f"{case}-seed-{index}-{ensemble}"
                    scored = score_pair(stats[key]["stock"], stats[key]["spiral"],
                                        contract["gates"])
                    scored.update({"seed_index": index, "ensemble": ensemble,
                                   "source_frame_sha256": metadata[key]["frame_sha256"],
                                   "stock_tpr_sha256": sha(tprs[(key, "stock")]),
                                   "spiral_tpr_sha256": sha(tprs[(key, "spiral")])})
                    receipt["pairs"].append(scored)
                    if scored["status"] != "PASS":
                        receipt["status"] = "FAIL"
            target_path = ROOT / f"{case}-short-dynamics-receipt.json"
            target_path.write_text(json.dumps(receipt, indent=2) + "\n")
            target_receipts[case] = {"status": receipt["status"], "path": str(target_path),
                                     "sha256": sha(target_path)}
        state.update({"status": "SHORT_DYNAMICS_PASS" if all(
            row["status"] == "PASS" for row in target_receipts.values()) else "SHORT_DYNAMICS_FAIL",
                      "target_receipts": target_receipts,
                      "completed_utc": datetime.now(timezone.utc).isoformat(),
                      "generality_status": "INSUFFICIENT_EVIDENCE",
                      "generality_reason": "Source conformations are independent velocity branches from one prepared state per target, not independently prepared equilibrium conformers."})
        if state["status"] != "SHORT_DYNAMICS_PASS":
            raise RuntimeError("one or more short-dynamics pairs failed the frozen gate")
    except Exception as error:
        state["status"] = "FAILED"
        state["error"] = repr(error)
        raise
    finally:
        (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps({"status": state["status"], "targets": state["target_receipts"],
                      "generality_status": state["generality_status"]}), flush=True)


if __name__ == "__main__":
    main()
