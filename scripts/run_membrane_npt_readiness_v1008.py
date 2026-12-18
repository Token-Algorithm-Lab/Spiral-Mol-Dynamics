#!/usr/bin/env python3
"""Extend membrane stock NPT checkpoints and gate readiness for a paired fork."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

import benchmark_spiral_vs_stock_five_target_v1008 as bench
import analyze_npt_relaxation_v1008 as relaxation


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
SOURCE = AUDIT / "crossclass-npt-dynamic-box-20261015-b"
ROOT = Path(os.environ.get(
    "SPIRAL_MEMBRANE_NPT_READINESS_ROOT",
    AUDIT / "membrane-npt-readiness-20261015-c",
))
CONTRACT = AUDIT / "spiral_md_membrane_npt_readiness_gate_20261015_v2.json"
STOCK = bench.STOCK_RUNTIME / "bin/gmx"
GPU_CPU = {1: (4, 20), 2: (5, 21), 3: (6, 22)}


def invoke(command: list[str], cwd: Path, output: Path, timeout: int = 180) -> str:
    result = subprocess.run(
        [str(value) for value in command], cwd=cwd, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        timeout=timeout, check=False,
    )
    output.write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"command failed rc={result.returncode}: {' '.join(map(str, command))}")
    return result.stdout


def prepare_extended_tpr(seed: int, folder: Path, continuation_ps: float) -> Path:
    source_tpr = SOURCE / "inputs" / f"membrane-seed-{seed}-npt" / "stock.tpr"
    output_tpr = folder / "extended.tpr"
    invoke(
        [STOCK, "convert-tpr", "-s", source_tpr, "-extend", str(continuation_ps),
         "-o", output_tpr],
        folder, folder / "convert-tpr.stdout",
    )
    return output_tpr


def run_seed(seed: int, contract: dict) -> dict:
    gpu, cpu = GPU_CPU[seed]
    folder = ROOT / f"seed-{seed}"
    folder.mkdir(parents=True)
    tpr = prepare_extended_tpr(seed, folder, contract["continuation_ps"])
    source_cpt = (SOURCE / "production-runs" / f"membrane-seed-{seed}-npt"
                  / "stock" / "run.cpt")
    template = json.loads(bench.TEMPLATES["stock"].read_text())
    command = template["command"]
    bench.option(command, "-c", str(cpu))
    bench.option(command, "-s", str(tpr))
    bench.option(command, "-cpi", str(source_cpt))
    bench.option(command, "-deffnm", str(folder / "run"))
    # mdrun interprets this override as steps added after the checkpoint.
    bench.option(command, "-nsteps", str(round(contract["continuation_ps"] / 0.002)))
    bench.option(command, "-gpu_id", "0")
    if "-noappend" not in command:
        command.append("-noappend")
    environment = template["environment"]
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for key in list(environment):
        if key.startswith("SPIRAL_"):
            del environment[key]

    inputs = [Path(__file__).resolve(), CONTRACT, tpr, source_cpt, STOCK,
              bench.STOCK_RUNTIME / "lib/libgromacs.so.11.0.0"]
    expected = [folder / f"run.part0002.{suffix}" for suffix in ("log", "edr", "gro")]
    template.update({
        "task_id": f"membrane-npt-readiness-seed-{seed}-20261015-c",
        "command": command,
        "cwd": str(folder),
        "lock_path": f"/home/ubuntu/spiral-md-targets/.gpu{gpu}.lock",
        "stdout_path": str(folder / "mdrun.stdout"),
        "stderr_path": str(folder / "mdrun.stderr"),
        "inputs": [{"path": str(path), "sha256": bench.sha256(path)} for path in inputs],
        "expected_outputs": [str(path) for path in expected],
    })
    bench.write_new(folder / "spec.json", template)
    subprocess.run(
        ["/usr/bin/python3", str(bench.RUNNER), "--spec", str(folder / "spec.json"),
         "--receipt", str(folder / "receipt.json")],
        check=True, timeout=7200,
    )
    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt["status"] != "PASS":
        raise RuntimeError(f"stable runner failed for membrane seed {seed}")
    combined = "\n".join(
        path.read_text(errors="replace")
        for path in (folder / "run.part0002.log", folder / "mdrun.stdout",
                     folder / "mdrun.stderr")
    )
    if "Finished mdrun" not in combined or re.search(
            r"Constraint error|can not be settled|\bnan\b|LINCS WARNING", combined, re.I):
        raise RuntimeError(f"unstable or incomplete continuation for membrane seed {seed}")

    xvg = folder / "energy.xvg"
    relaxation.export_energy(STOCK, folder / "run.part0002.edr", xvg)
    summary = relaxation.summarize(
        xvg, 0.0, contract["block_ps"])
    window_start = summary["time_ps"][1] - contract["analysis_window_ps"]
    legends, rows = relaxation.read_xvg(xvg)
    columns = {relaxation.normalize(name): index + 1 for index, name in enumerate(legends)}
    rows = [row for row in rows if row[0] >= window_start - 1e-8]
    window_xvg = folder / "analysis-window.xvg"
    with window_xvg.open("x") as stream:
        for index, name in enumerate(legends):
            stream.write(f'@ s{index} legend "{name}"\n')
        for row in rows:
            stream.write(" ".join(f"{value:.12g}" for value in row) + "\n")
    window = relaxation.summarize(window_xvg, 0.0, contract["block_ps"])
    gates = contract["gates"]
    checks = {
        "volume_relative_slope": abs(window["volume_nm3"]["relative_slope_per_ns"])
        <= gates["absolute_volume_relative_slope_per_ns_max"],
        "density_relative_slope": abs(window["density_kg_m3"]["relative_slope_per_ns"])
        <= gates["absolute_density_relative_slope_per_ns_max"],
        "volume_first_last_block": abs(
            window["volume_nm3"]["first_last_block_relative_delta"])
        <= gates["absolute_first_last_block_volume_relative_delta_max"],
        "density_first_last_block": abs(
            window["density_kg_m3"]["first_last_block_relative_delta"])
        <= gates["absolute_first_last_block_density_relative_delta_max"],
    }
    return {
        "seed": seed, "gpu": gpu, "cpu": cpu,
        "source_checkpoint_sha256": bench.sha256(source_cpt),
        "extended_tpr_sha256": bench.sha256(tpr),
        "stable_runner_receipt_sha256": bench.sha256(folder / "receipt.json"),
        "full_continuation": summary, "analysis_window": window,
        "checks": checks, "status": "PASS" if all(checks.values()) else "FAIL",
    }


def main() -> None:
    contract = json.loads(CONTRACT.read_text())
    diagnostic = SOURCE / "relaxation-diagnostic.json"
    if bench.sha256(diagnostic) != contract["source_relaxation_receipt_sha256"]:
        raise RuntimeError("source relaxation receipt identity changed")
    bench.preflight()
    ROOT.mkdir(exist_ok=False)
    state = {
        "schema": "spiral.md.membrane-npt-readiness/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": bench.sha256(CONTRACT),
        "executor_sha256": bench.sha256(Path(__file__).resolve()),
        "seeds": {},
    }
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(run_seed, seed, contract): seed for seed in contract["seeds"]}
        for future in as_completed(futures):
            row = future.result()
            state["seeds"][f"seed-{row['seed']}"] = row
            (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
            print(f"SEED_COMPLETE {row['seed']} {row['status']}", flush=True)

    pressure_mean = statistics.fmean(
        row["analysis_window"]["pressure_bar"]["mean"] for row in state["seeds"].values())
    pressure_check = abs(pressure_mean - 1.0) <= contract["gates"][
        "three_seed_pressure_target_mean_delta_bar_max"]
    all_pass = pressure_check and all(
        row["status"] == "PASS" for row in state["seeds"].values())
    state.update({
        "three_seed_pressure_bar_mean": pressure_mean,
        "three_seed_pressure_check": pressure_check,
        "status": contract["decision"]["pass"] if all_pass else contract["decision"]["fail"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print(state["status"], flush=True)


if __name__ == "__main__":
    main()
