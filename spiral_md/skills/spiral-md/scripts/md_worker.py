"""Execute administrator-pinned Spiral-MD profiles; no client shell commands."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def engine_environment(profile, output=None, devices=None):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("SPIRAL_", "GMX_", "OMP_", "CUDA_VISIBLE_DEVICES"))}
    env.update(profile.get("environment", {}))
    env.update(OMP_NUM_THREADS=str(profile["cpu_threads"]), OMP_DYNAMIC="FALSE",
               GMX_MAXBACKUP="-1")
    if output is not None:
        env.update(SPIRAL_GPU_NATIVE_DIR=str(output), SPIRAL_GPU_AUDIT_DIR=str(output))
    if devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = devices
    return env


def command(argv, env, timeout=90, input_text=None):
    try:
        result = subprocess.run(argv, env=env, input=input_text, capture_output=True, text=True,
                                timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"engine inspection timed out: {argv[1]}") from exc
    if result.returncode:
        raise ValueError(f"engine command failed ({argv[1]}): {result.stderr[-1500:]}")
    return result.stdout + "\n" + result.stderr


def load_profile(path, name):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    profile = config.get("profiles", {}).get(name)
    if not isinstance(profile, dict) or profile.get("enabled") is not True:
        raise ValueError(f"Spiral-MD engine profile is not enabled: {name}")
    for field in ("build_id", "gmx", "components", "cpu_threads", "max_steps",
                  "timeout_seconds", "pme_orders", "native_banner"):
        if field not in profile:
            raise ValueError(f"engine profile is missing {field}")
    for field in ("cpu_threads", "max_steps", "timeout_seconds"):
        if type(profile[field]) is not int or profile[field] < 1:
            raise ValueError(f"engine profile {field} must be a positive integer")
    if not profile["native_banner"] or profile.get("environment", {}).get("SPIRAL_GPU_NATIVE") != "1":
        raise ValueError("profile must explicitly enable and identify Spiral native execution")
    roles = {item.get("role") for item in profile["components"]}
    if not {"gmx", "libgromacs", "esp_plugin"}.issubset(roles):
        raise ValueError("profile must pin gmx, libgromacs and ESP plugin components")
    identities = []
    for component in profile["components"]:
        path = Path(component["path"]).resolve(strict=True)
        actual = sha256(path)
        if actual != component.get("sha256"):
            raise ValueError(f"engine component hash mismatch: {component['role']}")
        identities.append({"role": component["role"], "sha256": actual})
    gmx = Path(profile["gmx"]).resolve(strict=True)
    if not any(item["role"] == "gmx" and Path(item["path"]).resolve() == gmx
               for item in profile["components"]):
        raise ValueError("profile executable does not match its pinned gmx component")
    env = engine_environment(profile)
    linked = command(["ldd", str(gmx)], env)
    if "not found" in linked:
        raise ValueError("Spiral-MD dynamic-library dependencies are incomplete")
    for component in profile["components"]:
        if component["role"] == "gmx":
            continue
        soname = component.get("soname")
        if not soname:
            raise ValueError("every shared-library component needs its actual soname")
        match = re.search(r"^\s*" + re.escape(soname) + r"\s+=>\s+(\S+)", linked, re.MULTILINE)
        absolute = re.search(r"^\s*(/\S*/" + re.escape(soname) + r")\s+\(", linked, re.MULTILINE)
        loaded = match.group(1) if match else absolute.group(1) if absolute else None
        if loaded is None or Path(loaded).resolve() != Path(component["path"]).resolve():
            raise ValueError(f"loaded engine component differs from profile: {soname}")
    version = command([str(gmx), "--version"], env)
    if not re.search(r"GPU support:\s+CUDA", version):
        raise ValueError("Spiral-MD profile is not a CUDA build")
    profile = {**profile, "gmx": str(gmx), "profile_id": name}
    return profile, identities, version


def parse_tpr_dump(text):
    def value(key):
        match = re.search(r"^\s*" + re.escape(key) + r"\s*=\s*(\S+)", text, re.MULTILINE)
        if not match:
            raise ValueError(f"TPR inspection is missing {key}")
        return match.group(1)

    result = {key: value(key).lower() for key in (
        "integrator", "tcoupl", "pcoupl", "coulombtype", "vdw-type", "pbc", "free-energy"
    )}
    for key in ("nsteps", "init-step", "pme-order", "fourier-nx", "fourier-ny", "fourier-nz",
                "natoms", "nstxout-compressed", "nstenergy"):
        result[key] = int(value(key))
    for key in ("dt", "tinit", "rcoulomb", "epsilon-r"):
        result[key] = float(value(key))
    box = re.findall(r"^\s*box\[\s*\d+\]\s*=\s*\{([^}]+)\}", text, re.MULTILINE)
    if len(box) != 3:
        raise ValueError("TPR inspection requires the actual box matrix")
    result["box_nm"] = [[float(part) for part in row.split(",")] for row in box]
    return result


def validate_tpr(settings, profile, duration_ns):
    for key, allowed in {
        "integrator": {"md"}, "tcoupl": {"no", "v-rescale"}, "pcoupl": {"no"},
        "coulombtype": {"pme"}, "vdw-type": {"cut-off"}, "pbc": {"xyz"},
        "free-energy": {"no"},
    }.items():
        if settings[key] not in allowed:
            raise ValueError(f"native profile does not support TPR {key}={settings[key]}")
    if settings["init-step"] != 0 or settings["nsteps"] < 1:
        raise ValueError("native profile requires a prepared TPR starting at integration step zero")
    if not 0 < settings["dt"] <= 0.002 or not math.isfinite(settings["dt"]):
        raise ValueError("native profile requires dt in (0, 0.002] ps")
    if settings["rcoulomb"] != 1 or settings["epsilon-r"] != 1:
        raise ValueError("native profile requires rcoulomb=1 nm and epsilon-r=1")
    order = settings["pme-order"]
    if order not in profile["pme_orders"]:
        raise ValueError("TPR PME order is not supported by this registered profile")
    grid = [settings[f"fourier-n{axis}"] for axis in "xyz"]
    if any(n < order or n > 256 for n in grid) or math.prod(grid) > 4194304:
        raise ValueError("TPR grid is outside the native general-layout bounds")
    if profile.get("environment", {}).get("SPIRAL_GPU_GENERAL_EXPERIMENT") != "1":
        side = 96 if order == 4 else 72 if order == 6 else None
        if grid != [side] * 3:
            raise ValueError("this profile has not enabled the native general-grid contract")
    box = settings["box_nm"]
    if any(not math.isfinite(x) for row in box for x in row) or any(box[i][i] <= 0 for i in range(3)):
        raise ValueError("invalid periodic box")
    if any(abs(box[i][j]) > 1e-8 for i in range(3) for j in range(3) if i != j):
        raise ValueError("this native profile requires an orthorhombic periodic box")
    if duration_ns is None:
        return None
    steps_float = duration_ns * 1000 / settings["dt"]
    steps = round(steps_float)
    if steps < 1 or not math.isclose(steps_float, steps, rel_tol=0, abs_tol=1e-6):
        raise ValueError("duration_ns must be an integer number of TPR integration steps")
    if steps > min(profile["max_steps"], settings["nsteps"]):
        maximum_ns = min(profile["max_steps"], settings["nsteps"]) * settings["dt"] / 1000
        raise ValueError(f"requested duration exceeds the registered/prepared limit ({maximum_ns:g} ns)")
    if settings["nstxout-compressed"] < 1 or settings["nstxout-compressed"] > steps:
        raise ValueError("prepared TPR must write compressed coordinates within the requested duration")
    if settings["nstenergy"] < 1 or settings["nstenergy"] > steps:
        raise ValueError("prepared TPR must write energy samples within the requested duration")
    return steps


def validate_request(request):
    if request["operation"] == "analyze":
        receipt = request["simulation"]
        hashes = receipt.get("output_sha256", {})
        for key, path_key in (("tpr", "tpr_path"), ("trajectory", "trajectory_path")):
            if sha256(request[path_key]) != hashes.get(key):
                raise ValueError(f"simulation {key} hash mismatch")
        return {"source_job": receipt["job_id"], "selection": request["selection"],
                "stride": request["stride"], "timeout_seconds": 1800}
    manifest = request["manifest"]
    if not isinstance(manifest.get("coordinate_frame"), str) or not manifest["coordinate_frame"].strip():
        raise ValueError("prepared system must name its coordinate frame")
    candidates = manifest.get("candidate_ids")
    if not isinstance(candidates, list) or any(not isinstance(x, str) or not x for x in candidates):
        raise ValueError("candidate_ids must be a list; use an empty list for apo")
    preparation = manifest.get("preparation", {})
    if not isinstance(preparation, dict) or any(
        not isinstance(preparation.get(key), str) or not preparation[key].strip()
        for key in ("force_field", "protonation", "equilibration")
    ):
        raise ValueError("preparation must record force field, protonation and equilibration provenance")
    if sha256(request["tpr_path"]) != manifest.get("tpr_sha256"):
        raise ValueError("prepared TPR hash mismatch")
    profile, identities, version = load_profile(request["profiles_path"], manifest.get("engine_profile"))
    dump = command([profile["gmx"], "dump", "-s", request["tpr_path"]], engine_environment(profile))
    settings = parse_tpr_dump(dump)
    steps = validate_tpr(settings, profile, request.get("duration_ns"))
    return {"engine_profile": profile["profile_id"], "build_id": profile["build_id"],
            "engine_components": identities, "engine_version": version,
            "tpr": settings, "requested_steps": steps,
            "limits": {"max_steps": profile["max_steps"], "pme_orders": profile["pme_orders"],
                       "max_prepared_duration_ns": min(profile["max_steps"], settings["nsteps"]) * settings["dt"] / 1000},
            "timeout_seconds": profile["timeout_seconds"],
            "chemical_preparation": "declared provenance; not independently validated",
            "scope": "registered native engine; one local GPU; no CPU/stock fallback"}


def summarize_completion(stdout, log, banner, steps):
    combined = stdout + "\n" + log
    if "Finished mdrun" not in log or banner not in combined:
        raise ValueError("simulation did not finish with the registered Spiral native path")
    # epsilon-rf=inf is a valid input parameter, not an infinite measured energy.
    measured = re.sub(r"^\s*epsilon-rf\s*=\s*inf\s*$", "", combined, flags=re.MULTILINE | re.I)
    if re.search(r"LINCS WARNING|SHAKE did not converge|Fatal error|\bnan\b|\binf\b", measured, re.I):
        raise ValueError("simulation contains constraint, fatal or non-finite warnings; inspect MD logs")
    native = re.search(r"SPIRAL native destroy:\s*calls=(\d+).*?status=(\d+)", combined)
    if not native or int(native.group(1)) < steps + 1 or int(native.group(2)) != 0:
        raise ValueError("native completion/call-count evidence is missing or incomplete")
    performance = re.search(r"Performance:\s+([\d.eE+-]+)", log)
    return {"native_calls": int(native.group(1)), "native_status": int(native.group(2)),
            "ns_per_day": float(performance.group(1)) if performance else None,
            "constraint_warnings": 0}


def energy_quality(text):
    legends = dict(re.findall(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', text))
    if list(legends.values()) != ["Potential", "Total Energy", "Temperature"]:
        raise ValueError("energy extraction did not deliver the requested three terms")
    rows = [[float(value) for value in line.split()] for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "@"))]
    if len(rows) < 2 or any(len(row) != 4 or not all(math.isfinite(x) for x in row) for row in rows):
        raise ValueError("simulation energy data are missing, incomplete, or non-finite")
    if any(right[0] <= left[0] for left, right in zip(rows, rows[1:])):
        raise ValueError("simulation energy times are not strictly increasing")
    return {"samples": len(rows), "first_time_ps": rows[0][0], "last_time_ps": rows[-1][0],
            "minimum_temperature_K": min(row[3] for row in rows),
            "maximum_temperature_K": max(row[3] for row in rows),
            "finite": True, "equilibrium_convergence_claim": False}


def trajectory_quality(text, settings, steps):
    atoms = re.search(r"# Atoms\s+(\d+)", text)
    first = re.search(r"Reading frame\s+0\s+time\s+([\d.eE+-]+)", text)
    last = re.search(r"Last frame\s+(\d+)\s+time\s+([\d.eE+-]+)", text)
    if not atoms or int(atoms.group(1)) != settings["natoms"]:
        raise ValueError("trajectory must contain the full prepared system in topology order")
    if not first or not last or int(last.group(1)) < 1:
        raise ValueError("trajectory must contain at least two coordinate frames")
    start, end = float(first.group(1)), float(last.group(2))
    expected_end = settings["tinit"] + steps * settings["dt"]
    tolerance = settings["nstxout-compressed"] * settings["dt"] + 1e-3
    if not all(math.isfinite(x) for x in (start, end)) or end <= start:
        raise ValueError("trajectory time coverage is invalid")
    if abs(start - settings["tinit"]) > 1e-3 or abs(end - expected_end) > tolerance:
        raise ValueError("trajectory does not cover the requested simulation duration")
    return {"atoms": int(atoms.group(1)), "frames": int(last.group(1)) + 1,
            "first_time_ps": start, "last_time_ps": end}


def simulate(request, inspection):
    output = Path(request["output"])
    profile, _, _ = load_profile(request["profiles_path"], request["manifest"]["engine_profile"])
    devices = request.get("gpu_devices")
    if devices is None:
        raise ValueError("simulation has no scheduler-assigned GPU")
    env = engine_environment(profile, output, devices)
    shutil.copyfile(request["tpr_path"], output / "run.tpr")
    if sha256(output / "run.tpr") != request["manifest"]["tpr_sha256"]:
        raise ValueError("prepared TPR changed between validation and execution")
    steps = inspection["requested_steps"]
    argv = [profile["gmx"], "mdrun", "-s", str(output / "run.tpr"),
            "-deffnm", str(output / "run"), "-nsteps", str(steps),
            "-ntmpi", "1", "-ntomp", str(profile["cpu_threads"]), "-gpu_id", "0",
            "-nb", "gpu", "-pme", "gpu", "-bonded", "gpu", "-update", "gpu",
            "-pin", "off", "-notunepme"]
    start = time.monotonic()
    with (output / "mdrun.stdout").open("w", encoding="utf-8") as stdout:
        try:
            result = subprocess.run(argv, cwd=output, env=env, stdout=stdout,
                                    stderr=subprocess.STDOUT, timeout=profile["timeout_seconds"])
        except subprocess.TimeoutExpired as exc:
            raise ValueError("simulation exceeded the registered runtime bound; logs retained") from exc
    if result.returncode:
        raise ValueError(f"Spiral-MD exited {result.returncode}; logs retained; no fallback attempted")
    completion = summarize_completion((output / "mdrun.stdout").read_text(errors="replace"),
                                      (output / "run.log").read_text(errors="replace"),
                                      profile["native_banner"], steps)
    files = {"tpr": "run.tpr", "trajectory": "run.xtc", "energy": "run.edr", "coordinates": "run.gro"}
    for name in files.values():
        if not (output / name).is_file() or not (output / name).stat().st_size:
            raise ValueError(f"simulation output missing or empty: {name}")
    trajectory_check = command([profile["gmx"], "check", "-f", str(output / "run.xtc")], env)
    (output / "trajectory-check.txt").write_text(trajectory_check, encoding="utf-8")
    trajectory_qc = trajectory_quality(trajectory_check, inspection["tpr"], steps)
    command([profile["gmx"], "energy", "-f", str(output / "run.edr"),
             "-o", str(output / "energies.xvg")], env,
            input_text="Potential\nTotal-Energy\nTemperature\n0\n")
    energy_qc = energy_quality((output / "energies.xvg").read_text(encoding="utf-8"))
    manifest = request["manifest"]
    return {"schema": "spiral.md.simulation.v1", "job_id": request["job_id"],
            "inspection": inspection, "completion": completion,
            "energy_qc": energy_qc, "trajectory_qc": trajectory_qc,
            "wall_seconds": time.monotonic() - start,
            "duration_ns": steps * inspection["tpr"]["dt"] / 1000,
            "input_refs": request["input_refs"], "coordinate_frame": manifest["coordinate_frame"],
            "candidate_ids": manifest["candidate_ids"], "preparation": manifest["preparation"],
            "device": {"cuda_visible_devices": devices, "logical_gpu": 0,
                       "binding_evidence": "scheduler placement and subprocess launch mask",
                       "requested_layout": {key: "gpu" for key in ("nonbonded", "pme", "bonded", "update")}},
            "output_refs": {key: f"job://{request['job_id']}/md/{name}" for key, name in files.items()},
            "output_sha256": {key: sha256(output / name) for key, name in files.items()},
            "limitations": ["Completion/QC evidence, not a proof of physical convergence or affinity."]}


def normalize_trajectory(request):
    source = request["simulation"]["inspection"]
    profile, identities, _ = load_profile(request["profiles_path"], source["engine_profile"])
    if identities != source["engine_components"]:
        raise ValueError("analysis engine components differ from the simulation receipt")
    output = Path(request["output"])
    structure = output / "analysis-reference.gro"
    trajectory = output / "analysis-whole.xtc"
    env = engine_environment(profile)
    conversion = command([profile["gmx"], "editconf", "-f", request["tpr_path"],
                          "-o", str(structure)], env)
    conversion += command([profile["gmx"], "trjconv", "-s", request["tpr_path"],
                           "-f", request["trajectory_path"], "-o", str(trajectory),
                           "-pbc", "whole"], env, timeout=1500, input_text="System\n")
    (output / "format-conversion.log").write_text(conversion, encoding="utf-8")
    return structure, trajectory


def analyze_coordinates(request, topology, trajectory, unwrap_fragments=False):
    import numpy as np
    import MDAnalysis as mda
    from MDAnalysis.analysis.align import rotation_matrix
    from MDAnalysis.transformations import NoJump, unwrap

    universe = mda.Universe(str(topology), str(trajectory))
    atoms = universe.select_atoms(request["selection"])
    if len(atoms) < 3:
        raise ValueError("analysis selection must contain at least three atoms")
    # Process every frame for NoJump continuity, then subsample the statistics.
    transforms = [unwrap(universe.atoms)] if unwrap_fragments else []
    universe.trajectory.add_transformations(*transforms, NoJump())
    output = Path(request["output"])
    reference = mean = accum = None
    count = 0
    times = []
    with (output / "rmsd.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "time_ps", "rmsd_angstrom"])
        for index, ts in enumerate(universe.trajectory):
            if index % request["stride"]:
                continue
            positions = atoms.positions.astype(np.float64)
            positions -= positions.mean(axis=0)
            if reference is None:
                reference = positions.copy()
                mean = np.zeros_like(positions)
                accum = np.zeros_like(positions)
            rotation, _ = rotation_matrix(positions, reference)
            positions = positions @ rotation.T
            count += 1
            delta = positions - mean
            mean += delta / count
            accum += delta * (positions - mean)
            rmsd = float(np.sqrt(np.mean(np.sum((positions - reference) ** 2, axis=1))))
            if not np.isfinite(positions).all() or not math.isfinite(rmsd):
                raise ValueError("non-finite trajectory coordinates")
            writer.writerow([index, float(ts.time), rmsd])
            times.append(float(ts.time))
    if count < 2:
        raise ValueError("analysis requires at least two sampled frames")
    rmsf = np.sqrt(np.sum(accum / count, axis=1))
    with (output / "rmsf.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["atom_index", "resid", "resname", "atom_name", "rmsf_angstrom"])
        for atom, value in zip(atoms, rmsf):
            writer.writerow([atom.index, atom.resid, atom.resname, atom.name, float(value)])
    return {"schema": "spiral.md.analysis.v1", "source_job": request["simulation"]["job_id"],
            "input_refs": request["simulation"]["input_refs"],
            "candidate_ids": request["simulation"]["candidate_ids"],
            "coordinate_frame": request["simulation"]["coordinate_frame"],
            "selection": request["selection"], "selected_atoms": len(atoms), "sampled_frames": count,
            "stride": request["stride"], "first_time_ps": times[0], "last_time_ps": times[-1],
            "alignment": "equal-weight fit to first sampled frame; whole molecules then NoJump",
            "rmsf": "population RMSF per selected atom after rigid-body alignment (angstrom)",
            "limitations": ["RMSF is per selected atom, not residue-averaged for multi-atom selections.",
                            "Structural sampling only; no pocket volume, affinity or convergence claim.",
                            "Disconnected fragments retain their initial periodic-image relationship."]}


def analyze(request):
    topology, trajectory = normalize_trajectory(request)
    receipt = analyze_coordinates(request, topology, trajectory)
    receipt["topology_reader"] = "simulation engine converts its TPR to GRO; MDAnalysis reads GRO/XTC"
    receipt["periodic_boundary_handling"] = "simulation engine trjconv -pbc whole; every frame processed by NoJump"
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    output = Path(request["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    inspection = validate_request(request)
    operation = request["operation"]
    if operation == "simulate":
        receipt = simulate(request, inspection)
        name = "md_receipt.json"
    elif operation == "analyze":
        receipt = analyze(request)
        name = "analysis.json"
    else:
        receipt = {"schema": "spiral.md.preflight.v1", "inspection": inspection,
                   "input_refs": request["input_refs"]}
        name = "preflight.json"
    write_json(output / name, receipt)
    report = "<!doctype html><meta charset='utf-8'><title>Spiral-MD</title><h1>Spiral-MD "
    report += html.escape(operation) + "</h1><pre>" + html.escape(json.dumps(receipt, indent=2)) + "</pre>"
    (output / "report.html").write_text(report, encoding="utf-8")
    print(json.dumps({"operation": operation, "receipt": name}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, ImportError) as exc:
        print(f"Spiral-MD: {exc}", file=sys.stderr)
        raise SystemExit(1)
