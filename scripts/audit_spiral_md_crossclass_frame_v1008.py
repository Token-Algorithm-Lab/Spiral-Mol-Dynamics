#!/usr/bin/env python3
"""Single-frame total-operator screen for water, DNA, and membrane systems."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import benchmark_spiral_vs_stock_five_target_v1008 as bench
from prepare_spiral_md_crossclass_v1008 import MD
from screen_spiral_md_crossclass_v1008 import CASES


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
ROOT = AUDIT / "crossclass-20261015-frame-a"
DOUBLE = Path("/home/ubuntu/build/gromacs-2026.3-double-reference/bin/gmx_d")
STOCK = bench.STOCK_RUNTIME / "bin/gmx"
OUTPUT_FIELDS = ("Potential", "Vir-XX", "Vir-XY", "Vir-XZ", "Vir-YX",
                 "Vir-YY", "Vir-YZ", "Vir-ZX", "Vir-ZY", "Vir-ZZ")
SETTINGS = {
    "stock": ("0.04", 4, "1e-6", STOCK),
    "spiral": ("0.16", 6, "1e-5", STOCK),
    "reference_mid": ("0.05", 8, "1e-9", DOUBLE),
    "reference_tight": ("0.03", 10, "1e-10", DOUBLE),
    "precision_floor": ("0.03", 10, "1e-10", STOCK),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def invoke(command: list[str | Path], cwd: Path, log: Path, *, stdin: str | None = None,
           env: dict[str, str] | None = None, timeout: int = 1800) -> str:
    result = subprocess.run(list(map(str, command)), cwd=cwd, input=stdin, text=True,
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=timeout)
    log.write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"{command[0]} rc={result.returncode}: {result.stdout[-1200:]}")
    return result.stdout


def mdp_text(spacing: str, order: int, rtol: str) -> str:
    text = MD.format(steps=1, gen_vel="no", continuation="yes", spacing=spacing,
                     order=order, rtol=rtol)
    for old, new in (("nstlog = 1000", "nstlog = 1"),
                     ("nstenergy = 1000", "nstenergy = 1"),
                     ("nstxout = 0", "nstxout = 1"),
                     ("nstfout = 0", "nstfout = 1")):
        text = text.replace(old, new)
    return text + "nstcalcenergy = 1\n"


def make_tpr(case: str, name: str, prepared: Path, frame: Path, root: Path) -> Path:
    spacing, order, rtol, gmx = SETTINGS[name]
    mdp = root / f"{name}.mdp"
    mdp.write_text(mdp_text(spacing, order, rtol))
    tpr = root / f"{name}.tpr"
    output = invoke([gmx, "grompp", "-f", mdp, "-c", frame,
                     "-p", prepared / "topol.top", "-o", tpr,
                     *(["-maxwarn", "1"] if case == "membrane" else [])],
                    prepared, root / f"{name}-grompp.stdout", timeout=180)
    warnings = output.count("WARNING ")
    if case == "membrane":
        charge = re.findall(r"System has non-zero total charge:\s*([-+\d.eE]+)", output)
        if (warnings != 1 or len(charge) != 1 or abs(float(charge[0])) >= 1e-3 or
                "You are using Ewald electrostatics in a system with net charge" not in output):
            raise RuntimeError(f"unexpected membrane grompp warning: {name}, {charge}, {warnings}")
    elif warnings:
        raise RuntimeError(f"unexpected grompp warning: {name}, {warnings}")
    return tpr


def read_xvg(path: Path) -> tuple[float, list[float]]:
    lines = [line for line in path.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith(("#", "@"))]
    if not lines:
        raise RuntimeError(f"empty xvg: {path}")
    values = list(map(float, lines[0].split()))
    if not all(map(math.isfinite, values)):
        raise RuntimeError(f"nonfinite xvg: {path}")
    return values[0], values[1:]


def metrics(values: list[float], reference: list[float]) -> dict:
    if len(values) != len(reference):
        raise RuntimeError("observable shape mismatch")
    difference = [a - b for a, b in zip(values, reference)]
    absolute = math.sqrt(math.fsum(value * value for value in difference))
    scale = math.sqrt(math.fsum(value * value for value in reference))
    return {"l2_absolute": absolute, "l2_relative": absolute / max(scale, 1e-30)}


def score(left: dict, right: dict) -> dict:
    force = metrics(left["force"], right["force"])
    residual_per_atom = [math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(
        left["force"][i:i + 3], right["force"][i:i + 3])))
                         for i in range(0, len(left["force"]), 3)]
    tail = sorted(residual_per_atom)
    force.update({"max_atom_absolute": tail[-1],
                  "p99_atom_absolute": tail[min(len(tail) - 1, int(0.99 * len(tail)))],
                  "net_force_residual": [math.fsum(left["force"][axis::3]) -
                                         math.fsum(right["force"][axis::3])
                                         for axis in range(3)]})
    energy = left["energy"][0] - right["energy"][0]
    virial = metrics(left["energy"][1:], right["energy"][1:])
    return {"force": force,
            "potential_delta_kj_mol": energy,
            "potential_relative": abs(energy) / max(abs(right["energy"][0]), 1),
            "virial": virial}


def run_cpu(name: str, tpr: Path, root: Path) -> dict:
    folder = root / name
    folder.mkdir()
    gmx = SETTINGS[name][3]
    command = [gmx, "mdrun", "-s", tpr, "-deffnm", folder / "run", "-nsteps", "1",
               "-ntmpi", "1", "-ntomp", "4", "-nb", "cpu", "-pme", "cpu",
               "-bonded", "cpu", "-update", "cpu", "-pin", "off", "-notunepme"]
    invoke(command, folder, folder / "mdrun.stdout", timeout=1800)
    if not (folder / "run.trr").is_file():
        raise RuntimeError(f"missing force trajectory: {name}")
    return {"status": "PASS", "command": list(map(str, command)),
            "tpr_sha256": sha(tpr), "run_log_sha256": sha(folder / "run.log")}


def export(name: str, tpr: Path, root: Path, *, suffix: str = "") -> dict:
    folder = root / name
    gmx = SETTINGS[name][3]
    force_file = f"forces{suffix}.xvg"
    energy_file = f"energy{suffix}.xvg"
    invoke([gmx, "traj", "-f", folder / "run.trr", "-s", tpr, "-fp",
            "-of", folder / force_file], folder, folder / f"forces-export{suffix}.stdout",
           stdin="System\n", timeout=600)
    invoke([gmx, "energy", "-f", folder / "run.edr", "-o", folder / energy_file,
            "-dp"], folder, folder / f"energy-export{suffix}.stdout",
           stdin="\n".join(OUTPUT_FIELDS) + "\n0\n", timeout=600)
    force_time, force = read_xvg(folder / force_file)
    energy_time, energy = read_xvg(folder / energy_file)
    if len(energy) != 10 or len(force) % 3 or abs(force_time - energy_time) > 1e-6:
        raise RuntimeError(f"invalid observable shape/times: {name}")
    return {"time_ps": force_time, "force": force, "energy": energy,
            "sha256": {field: sha(folder / field)
                       for field in (force_file, energy_file, "run.trr", "run.edr")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--frame", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    prepared = CASES[args.case]["prepared"]
    frame = args.frame or prepared / "eq.gro"
    root = args.root / args.case / args.run_name if args.run_name else args.root / args.case
    if args.rescore:
        previous = json.loads((root / "result.json").read_text())
        if previous["status"] != "STATIC_SINGLE_FRAME_SCORED":
            raise RuntimeError("original run must be complete before rescore")
        tprs = {name: root / f"{name}.tpr" for name in SETTINGS}
        for name, tpr in tprs.items():
            if sha(tpr) != previous["arms"][name]["tpr_sha256"]:
                raise RuntimeError(f"TPR identity changed: {name}")
        if (sha(frame) != previous["initial_frame_sha256"] or
                sha(prepared / "topol.top") != previous["topology_sha256"]):
            raise RuntimeError("prepared input identity changed")
        report = {key: value for key, value in previous.items()
                  if key not in ("error_vs_tight", "observables_sha256", "frame_time_ps")}
        report["schema"] = "spiral.md.crossclass-single-frame/v2"
        report["supersedes_sha256"] = sha(root / "result.json")
        report["correction"] = "Double-precision TRR/EDR exported with gmx_d, not gmx"
        observables = {name: export(name, tprs[name], root, suffix="-v2")
                       for name in SETTINGS}
        times = {name: row["time_ps"] for name, row in observables.items()}
        if max(times.values()) - min(times.values()) > 1e-6:
            raise RuntimeError(f"force frame time mismatch: {times}")
        report["frame_time_ps"] = times
        report["observables_sha256"] = {name: row["sha256"]
                                         for name, row in observables.items()}
        tight = observables["reference_tight"]
        report["error_vs_tight"] = {name: score(row, tight)
                                    for name, row in observables.items()
                                    if name != "reference_tight"}
        (root / "result-v2.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"case": args.case, "status": report["status"],
                          "error_vs_tight": report["error_vs_tight"]}), flush=True)
        return
    report = {
        "schema": "spiral.md.crossclass-single-frame/v1", "status": "RUNNING",
        "case": args.case, "scope": "same initial GRO frame; total force, potential and virial only",
        "prepared_sha256": sha(prepared / "preparation-result.json"),
        "initial_frame_sha256": sha(frame),
        "topology_sha256": sha(prepared / "topol.top"),
        "double_gmx_sha256": sha(DOUBLE), "arms": {},
    }
    root.mkdir(parents=True, exist_ok=False)
    try:
        tprs = {name: make_tpr(args.case, name, prepared, frame, root) for name in SETTINGS}
        run_target = args.run_name or args.case
        bench.ASSIGNMENTS = {run_target: {"gpu": CASES[args.case]["gpu"],
                                         "cpu": CASES[args.case]["cpu"]}}
        bench.TPR_HASHES = {run_target: (sha(tprs["stock"]), sha(tprs["spiral"]))}
        bench.tpr_for = lambda case, engine: tprs[engine]
        bench.preflight()
        for name in SETTINGS:
            if name in ("stock", "spiral"):
                parent = args.root / args.case if args.run_name else args.root
                row = bench.run_arm(run_target, name, 1, 0, parent)
                report["arms"][name] = {"status": "PASS", "runner": row}
            else:
                report["arms"][name] = run_cpu(name, tprs[name], root)
            report["arms"][name]["tpr_sha256"] = sha(tprs[name])
            (root / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        observables = {name: export(name, tprs[name], root) for name in SETTINGS}
        times = {name: row["time_ps"] for name, row in observables.items()}
        if max(times.values()) - min(times.values()) > 1e-6:
            raise RuntimeError(f"force frame time mismatch: {times}")
        report["frame_time_ps"] = times
        report["observables_sha256"] = {name: row["sha256"]
                                         for name, row in observables.items()}
        tight = observables["reference_tight"]
        report["error_vs_tight"] = {name: score(row, tight) for name, row in observables.items()
                                    if name != "reference_tight"}
        report["status"] = "STATIC_SINGLE_FRAME_SCORED"
        report["limitations"] = ["One frame only; no multiframe or dynamic error gate",
                                 "No performance authorization from this report"]
    except Exception as error:
        report["status"] = "FAIL"
        report["error"] = repr(error)
        raise
    finally:
        (root / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"case": args.case, "status": report["status"],
                      "error_vs_tight": report["error_vs_tight"]}), flush=True)


if __name__ == "__main__":
    main()
