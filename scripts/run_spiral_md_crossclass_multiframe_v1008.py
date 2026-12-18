#!/usr/bin/env python3
"""Run the frozen three-target, three-seed Spiral-MD multiframe gate on V100-8."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

import benchmark_spiral_vs_stock_five_target_v1008 as bench
from prepare_spiral_md_crossclass_v1008 import MD
from screen_spiral_md_crossclass_v1008 import CASES


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
ROOT = Path(os.environ.get("SPIRAL_CROSSCLASS_ROOT",
                           AUDIT / "crossclass-multiframe-20261015-a"))
SEED_SOURCE = os.environ.get("SPIRAL_CROSSCLASS_SEED_SOURCE")
CONTRACT = AUDIT / "spiral_md_crossclass_multiframe_gate_20261015.json"
FRAME_AUDITOR = AUDIT / "audit_spiral_md_crossclass_frame_v1008.py"
ADJUDICATOR = AUDIT / "adjudicate_error.py"
STOCK = bench.STOCK_RUNTIME / "bin/gmx"
DOUBLE = Path("/home/ubuntu/build/gromacs-2026.3-double-reference/bin/gmx_d")
SEEDS = (1847, 2911, 4073)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command: list[str | Path], cwd: Path, log: Path, timeout: int = 3600) -> str:
    completed = subprocess.run(list(map(str, command)), cwd=cwd, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               timeout=timeout)
    log.write_text(completed.stdout)
    if completed.returncode:
        raise RuntimeError(f"command rc={completed.returncode}: {completed.stdout[-2000:]}")
    return completed.stdout


def prepare_seed_tpr(case: str, seed: int, folder: Path) -> Path:
    prepared = CASES[case]["prepared"]
    folder.mkdir(parents=True)
    mdp = folder / "seed.mdp"
    text = MD.format(steps=5000, gen_vel="yes", continuation="no", spacing="0.04",
                     order=4, rtol="1e-6").replace("gen-seed = 1641", f"gen-seed = {seed}")
    mdp.write_text(text)
    tpr = folder / "seed.tpr"
    command = [STOCK, "grompp", "-f", mdp, "-c", prepared / "eq.gro",
               "-p", prepared / "topol.top", "-o", tpr]
    if case == "membrane":
        command += ["-maxwarn", "1"]
    output = run(command, prepared, folder / "grompp.stdout", timeout=180)
    warnings = output.count("WARNING ")
    if case == "membrane":
        charge = re.findall(r"System has non-zero total charge:\s*([-+\d.eE]+)", output)
        if (warnings != 1 or len(charge) != 1 or abs(float(charge[0])) >= 1e-3 or
                "You are using Ewald electrostatics in a system with net charge" not in output):
            raise RuntimeError(f"unexpected membrane warning: {charge}, {warnings}")
    elif warnings:
        raise RuntimeError(f"unexpected seed grompp warnings: {case}/{seed}: {warnings}")
    return tpr


def volume_nm3(gro: Path) -> float:
    values = list(map(float, gro.read_text().splitlines()[-1].split()))
    if len(values) == 3:
        return math.prod(values)
    if len(values) != 9:
        raise RuntimeError(f"unsupported GRO box: {values}")
    xx, yy, zz, xy, xz, yx, yz, zx, zy = values
    matrix = ((xx, xy, xz), (yx, yy, yz), (zx, zy, zz))
    determinant = (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )
    return abs(determinant)


def metric_block(error: dict) -> dict:
    return {
        "force_absolute_l2_kj_mol_nm": error["force"]["l2_absolute"],
        "force_relative_l2": error["force"]["l2_relative"],
        "energy_abs_error_kj_mol": abs(error["potential_delta_kj_mol"]),
        "energy_relative_abs_error": error["potential_relative"],
        "virial_frobenius_error_kj_mol": error["virial"]["l2_absolute"],
    }


def gate(error: dict, volume: float, limits: dict) -> bool:
    return (
        error["force"]["l2_relative"] <= limits["force_relative_l2_max"]
        and error["potential_relative"] <= limits["energy_relative_abs_error_max"]
        and error["virial"]["l2_absolute"] / volume
        <= limits["virial_error_density_max_kj_mol_nm3"]
    )


def main() -> None:
    required = (CONTRACT, FRAME_AUDITOR, ADJUDICATOR, DOUBLE)
    if any(not path.is_file() for path in required):
        raise RuntimeError(f"missing required input: {[str(p) for p in required if not p.is_file()]}")
    contract = json.loads(CONTRACT.read_text())
    if (tuple(contract["conformation_protocol"]["velocity_seeds"]) != SEEDS or
            contract["targets"] != list(CASES)):
        raise RuntimeError("frozen contract does not match driver")
    ROOT.mkdir(exist_ok=False)
    state = {
        "schema": "spiral.md.crossclass-multiframe-run/v1", "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": sha(CONTRACT), "contract": contract,
        "seed_runs": {}, "frame_audits": {},
    }
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    try:
        if SEED_SOURCE:
            source_state_path = Path(SEED_SOURCE) / "state.json"
            source_state = json.loads(source_state_path.read_text())
            state["seed_source_state"] = str(source_state_path)
            state["seed_source_state_sha256"] = sha(source_state_path)
            state["seed_runs"] = source_state["seed_runs"]
            for case in CASES:
                for index, seed in enumerate(SEEDS, 1):
                    row = state["seed_runs"][case][f"seed-{index}"]
                    frame = Path(row["frame"])
                    if row["seed"] != seed or sha(frame) != row["frame_sha256"]:
                        raise RuntimeError(f"seed source identity mismatch: {case}/seed-{index}")
        else:
            tprs: dict[str, Path] = {}
            assignments: dict[str, dict[str, int]] = {}
            for case, case_row in CASES.items():
                for index, seed in enumerate(SEEDS, 1):
                    key = f"{case}-seed-{index}"
                    tprs[key] = prepare_seed_tpr(case, seed, ROOT / "seed-inputs" / key)
                    assignments[key] = {"gpu": case_row["gpu"], "cpu": case_row["cpu"]}
            bench.TPR_HASHES = {key: (sha(tpr), sha(tpr)) for key, tpr in tprs.items()}
            bench.ASSIGNMENTS = assignments
            bench.tpr_for = lambda target, engine: tprs[target]
            bench.preflight()
            for case in CASES:
                state["seed_runs"][case] = {}
                for index, seed in enumerate(SEEDS, 1):
                    key = f"{case}-seed-{index}"
                    row = bench.run_arm(key, "stock", 5000, 500, ROOT / "seed-runs")
                    frame = ROOT / "seed-runs" / key / "stock" / "run.gro"
                    state["seed_runs"][case][f"seed-{index}"] = {
                        "seed": seed, "frame": str(frame), "frame_sha256": sha(frame), "runner": row,
                    }
                    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
        for case in CASES:
            state["frame_audits"][case] = {}
            for index, _seed in enumerate(SEEDS, 1):
                group = f"seed-{index}"
                frame = Path(state["seed_runs"][case][group]["frame"])
                log = ROOT / f"audit-{case}-{group}.stdout"
                run(["/usr/bin/python3", FRAME_AUDITOR, case, "--root", ROOT / "frame-audits",
                     "--frame", frame, "--run-name", group], ROOT, log, timeout=3600)
                result_path = ROOT / "frame-audits" / case / group / "result.json"
                result = json.loads(result_path.read_text())
                if result["status"] != "STATIC_SINGLE_FRAME_SCORED":
                    raise RuntimeError(f"frame audit failed: {case}/{group}")
                state["frame_audits"][case][group] = {
                    "result": str(result_path), "result_sha256": sha(result_path)
                }
                (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")

        limits = contract["gates"]
        candidate_limits = {key: limits[key] for key in (
            "force_relative_l2_max", "energy_relative_abs_error_max",
            "virial_error_density_max_kj_mol_nm3")}
        samples = []
        supplemental = []
        for case in CASES:
            for index, _seed in enumerate(SEEDS, 1):
                group = f"seed-{index}"
                frame = Path(state["seed_runs"][case][group]["frame"])
                result_path = Path(state["frame_audits"][case][group]["result"])
                result = json.loads(result_path.read_text())
                errors = result["error_vs_tight"]
                volume = volume_nm3(frame)
                ref = errors["reference_mid"]
                reference_pass = (
                    ref["force"]["l2_relative"] <= limits["reference_force_relative_l2_max"]
                    and ref["potential_relative"] <= limits["reference_energy_relative_abs_error_max"]
                    and ref["virial"]["l2_absolute"] / volume
                    <= limits["reference_virial_error_density_max_kj_mol_nm3"]
                )
                samples.append({
                    "target_id": case, "frame_id": f"terminal-10ps-{group}",
                    "independence_group": group, "box_volume_nm3": volume,
                    "metrics": metric_block(errors["spiral"]),
                    "precision_floor": {
                        "force_relative_l2": errors["precision_floor"]["force"]["l2_relative"],
                        "energy_relative_abs_error": errors["precision_floor"]["potential_relative"],
                        "virial_error_density_kj_mol_nm3":
                            errors["precision_floor"]["virial"]["l2_absolute"] / volume,
                    },
                })
                supplemental.append({
                    "target_id": case, "frame_id": f"terminal-10ps-{group}",
                    "frame_sha256": sha(frame), "volume_nm3": volume,
                    "reference_convergence_pass": reference_pass,
                    "stock_gate_pass": gate(errors["stock"], volume, candidate_limits),
                    "spiral_gate_pass": gate(errors["spiral"], volume, candidate_limits),
                    "stock": errors["stock"], "spiral": errors["spiral"],
                    "reference_mid": ref, "precision_floor": errors["precision_floor"],
                    "frame_audit_sha256": sha(result_path),
                })
        audit_input = {
            "schema": "spiral-md.error-audit-input.v1", "claim_scope": "multi_frame",
            "observable": {"name": "full_total_operator", "isolation_method": "full-total",
                           "force_group": "all_atoms"},
            "comparison_contract": {
                "same_coordinates": True, "same_topology": True, "same_box": True,
                "same_atom_order": True, "same_hamiltonian": True, "same_observable": True,
                "same_restraints": True, "same_constraints": True, "same_cutoffs": True,
                "same_boundary_conditions": True,
                "reference_converged": all(row["reference_convergence_pass"] for row in supplemental),
                "reference_not_candidate_output": True,
                "isolation_mutation_verified": True,
                "candidate_reference_precision_match": False,
            },
            "gates": candidate_limits,
            "requirements": {"minimum_targets": 3,
                             "minimum_independent_frames_per_target": 3,
                             "require_short_dynamics": False},
            "artifacts_sha256": {
                "candidate_build": bench.BUILD_HASHES[bench.CANDIDATE / "build/lib/libgromacs.so.11.0.0"],
                "candidate_pairlist_plugin": bench.BUILD_HASHES[bench.CANDIDATE / "plugin/libspiralpairlist-general.so"],
                "candidate_esp_plugin": bench.BUILD_HASHES[bench.RELEASE / "plugin/libspiralesp-release-rebuild.so"],
                "reference_build": sha(DOUBLE), "protocol": sha(CONTRACT),
                "frame_auditor": sha(FRAME_AUDITOR), "adjudicator": sha(ADJUDICATOR),
            },
            "samples": samples, "short_dynamics": {"targets": []},
        }
        audit_path = ROOT / "audit-input.json"
        audit_path.write_text(json.dumps(audit_input, indent=2) + "\n")
        receipt_path = ROOT / "audit-receipt.json"
        adjudicator_output = run(["/usr/bin/python3", ADJUDICATOR, audit_path,
                                  "--output", receipt_path], ROOT,
                                 ROOT / "adjudicator.stdout", timeout=180)
        receipt = json.loads(receipt_path.read_text())
        state.update({"supplemental": supplemental, "audit_input_sha256": sha(audit_path),
                      "audit_receipt_sha256": sha(receipt_path),
                      "adjudicator_output": json.loads(adjudicator_output),
                      "status": receipt["status"],
                      "stock_all_pass": all(row["stock_gate_pass"] for row in supplemental),
                      "reference_all_converged": all(row["reference_convergence_pass"]
                                                     for row in supplemental),
                      "completed_utc": datetime.now(timezone.utc).isoformat()})
        if (state["status"] != "STATIC_MULTIFRAME_PASS" or not state["stock_all_pass"]
                or not state["reference_all_converged"]):
            raise RuntimeError("crossclass multiframe gate did not pass")
    except Exception as error:
        state["status"] = "FAILED"
        state["error"] = repr(error)
        raise
    finally:
        (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps({"status": state["status"], "stock_all_pass": state["stock_all_pass"],
                      "reference_all_converged": state["reference_all_converged"]}), flush=True)


if __name__ == "__main__":
    main()
