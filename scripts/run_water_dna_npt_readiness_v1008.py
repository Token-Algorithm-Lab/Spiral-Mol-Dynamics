#!/usr/bin/env python3
"""Create mature common stock NPT checkpoints for water and DNA."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

import analyze_npt_relaxation_v1008 as relaxation
import benchmark_spiral_vs_stock_five_target_v1008 as bench


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
SOURCE = AUDIT / "crossclass-npt-dynamic-box-20261015-b"
ROOT = Path(os.environ.get(
    "SPIRAL_WATER_DNA_NPT_READINESS_ROOT",
    AUDIT / "water-dna-npt-readiness-20261015-a",
))
CONTRACT = AUDIT / "spiral_md_water_dna_npt_readiness_gate_20261015.json"
STOCK = bench.STOCK_RUNTIME / "bin/gmx"
ASSIGNMENTS = {
    ("water", 1): (0, 0), ("water", 2): (1, 1), ("water", 3): (2, 2),
    ("dna", 1): (3, 3), ("dna", 2): (4, 20), ("dna", 3): (5, 21),
}


def run_arm(target: str, seed: int, steps: int, parent: Path, suffix: str) -> tuple[Path, dict]:
    key = f"{target}-seed-{seed}"
    gpu, cpu = ASSIGNMENTS[(target, seed)]
    folder = parent / key
    folder.mkdir(parents=True)
    source = SOURCE / "production-runs" / f"{target}-seed-{seed}-npt" / "stock"
    tpr = SOURCE / "inputs" / f"{target}-seed-{seed}-npt" / "stock.tpr"
    cpt = source / "run.cpt"
    template = json.loads(bench.TEMPLATES["stock"].read_text())
    command = template["command"]
    bench.option(command, "-c", str(cpu))
    bench.option(command, "-s", str(tpr))
    bench.option(command, "-cpi", str(cpt))
    bench.option(command, "-deffnm", str(folder / "run"))
    bench.option(command, "-nsteps", str(steps))
    bench.option(command, "-gpu_id", "0")
    if "-noappend" not in command:
        command.append("-noappend")
    environment = template["environment"]
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for name in list(environment):
        if name.startswith("SPIRAL_"):
            del environment[name]
    inputs = [Path(__file__).resolve(), CONTRACT, tpr, cpt, STOCK,
              bench.STOCK_RUNTIME / "lib/libgromacs.so.11.0.0"]
    expected = [folder / f"run.part0002.{ext}" for ext in ("log", "edr", "gro")]
    template.update({
        "task_id": f"water-dna-npt-readiness-{key}-{suffix}",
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
        check=True, timeout=3600,
    )
    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt["status"] != "PASS":
        raise RuntimeError(f"runner failed: {key}")
    combined = "\n".join(
        path.read_text(errors="replace") for path in
        (folder / "run.part0002.log", folder / "mdrun.stdout", folder / "mdrun.stderr")
    )
    if "Finished mdrun" not in combined or re.search(
            r"Constraint error|can not be settled|\bnan\b|LINCS WARNING", combined, re.I):
        raise RuntimeError(f"unstable continuation: {key}")
    return folder, {
        "target": target, "seed": seed, "gpu": gpu, "cpu": cpu,
        "steps": steps, "source_checkpoint_sha256": bench.sha256(cpt),
        "stable_runner_receipt_sha256": bench.sha256(folder / "receipt.json"),
    }


def analyze(target: str, seed: int, folder: Path, row: dict, contract: dict) -> dict:
    xvg = folder / "energy.xvg"
    relaxation.export_energy(STOCK, folder / "run.part0002.edr", xvg)
    legends, rows = relaxation.read_xvg(xvg)
    end = rows[-1][0]
    start = end - contract["analysis_window_ps"]
    rows = [values for values in rows if values[0] >= start - 1e-8]
    window_xvg = folder / "analysis-window.xvg"
    with window_xvg.open("x") as stream:
        for index, name in enumerate(legends):
            stream.write(f'@ s{index} legend "{name}"\n')
        for values in rows:
            stream.write(" ".join(f"{value:.12g}" for value in values) + "\n")
    window = relaxation.summarize(window_xvg, 0.0, contract["block_ps"])
    gates = contract["gates"][target]
    checks = {
        "volume_relative_slope": abs(window["volume_nm3"]["relative_slope_per_ns"])
        <= gates["absolute_volume_relative_slope_per_ns_max"],
        "density_relative_slope": abs(window["density_kg_m3"]["relative_slope_per_ns"])
        <= gates["absolute_density_relative_slope_per_ns_max"],
        "volume_first_last_block": abs(window["volume_nm3"]["first_last_block_relative_delta"])
        <= gates["absolute_first_last_block_volume_relative_delta_max"],
        "density_first_last_block": abs(window["density_kg_m3"]["first_last_block_relative_delta"])
        <= gates["absolute_first_last_block_density_relative_delta_max"],
    }
    return {**row, "analysis_window": window, "checks": checks,
            "status": "PASS" if all(checks.values()) else "FAIL"}


def main() -> None:
    contract = json.loads(CONTRACT.read_text())
    if bench.sha256(SOURCE / "state.json") != contract["source_state_sha256"]:
        raise RuntimeError("source state identity changed")
    if bench.sha256(SOURCE / "relaxation-diagnostic.json") != contract[
            "source_relaxation_receipt_sha256"]:
        raise RuntimeError("source relaxation identity changed")
    for target in contract["targets"]:
        for seed in contract["seeds"]:
            cpt = SOURCE / "production-runs" / f"{target}-seed-{seed}-npt" / "stock/run.cpt"
            if bench.sha256(cpt) != contract["source_checkpoint_sha256"][f"{target}-seed-{seed}"]:
                raise RuntimeError(f"source checkpoint identity changed: {target}/{seed}")
    bench.preflight()
    ROOT.mkdir(exist_ok=False)
    state = {
        "schema": "spiral.md.water-dna-npt-readiness/v1", "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": bench.sha256(CONTRACT),
        "executor_sha256": bench.sha256(Path(__file__).resolve()), "runs": {},
    }
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")

    canary_folder, canary = run_arm("water", 1, 1, ROOT / "canary", "canary")
    state["canary"] = canary
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print("READINESS_CANARY_PASS", flush=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            pool.submit(run_arm, target, seed, contract["additional_steps"],
                        ROOT / "runs", "production"): (target, seed)
            for target in contract["targets"] for seed in contract["seeds"]
        }
        for future in as_completed(futures):
            target, seed = futures[future]
            folder, row = future.result()
            scored = analyze(target, seed, folder, row, contract)
            state["runs"][f"{target}-seed-{seed}"] = scored
            (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
            print(f"READINESS_COMPLETE {target} {seed} {scored['status']}", flush=True)

    aggregates = {}
    all_pass = True
    for target in contract["targets"]:
        rows = [state["runs"][f"{target}-seed-{seed}"] for seed in contract["seeds"]]
        pressure = statistics.fmean(row["analysis_window"]["pressure_bar"]["mean"] for row in rows)
        pressure_pass = abs(pressure - 1.0) <= contract["gates"][target][
            "three_seed_pressure_target_mean_delta_bar_max"]
        aggregates[target] = {"three_seed_pressure_bar_mean": pressure,
                              "pressure_target_check": pressure_pass}
        all_pass = all_pass and pressure_pass and all(row["status"] == "PASS" for row in rows)
    state.update({
        "aggregates": aggregates,
        "status": contract["decision"]["pass"] if all_pass else contract["decision"]["fail"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })
    (ROOT / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    print(state["status"], flush=True)


if __name__ == "__main__":
    main()
