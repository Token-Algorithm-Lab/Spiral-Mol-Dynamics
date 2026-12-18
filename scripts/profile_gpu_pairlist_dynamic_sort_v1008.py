#!/usr/bin/env python3
"""Profile the dynamic-width pairlist-sort candidate on the two hard targets."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess


HOME = Path("/home/ubuntu")
AUDIT = HOME / "spiral-esp-audit"
RELEASE = AUDIT / "spiral-md-release-rebuild-20261011-a"
PORT = AUDIT / "spiral-md-pairlist-dynamic-sort-20261015-v1008-a"
CANDIDATE = PORT / "candidate-build-dynamic-sort-a"
INPUTS = AUDIT / "spiral-md-gpu-pairlist-port-20261015-v1008-a/five-target-performance-inputs-nst100"
ROOT = PORT / "hard-target-stage-profile-a"
RUNNER = AUDIT / "hardware-single-20260928/stable_eval_runner.py"
POLICY = AUDIT / "spiral-md-short-hermite-20261014/error_policy_20261004_v3.json"
TEMPLATE = RELEASE / (
    "equal-error-abba-five-target-rebuild-b/3ptb/3ptb-pair-2-spiral.spec.json"
)
CUDA_LIB = HOME / "opt/spiral-cuda-12.3/targets/x86_64-linux/lib"
TARGETS = ("1of6", "9nwy")
STEPS = 10000
RESET = 1000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new(path: Path, value: dict) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def replace_option(command: list[str], option: str, value: str) -> None:
    command[command.index(option) + 1] = value


def run_arm(target: str, arm: str) -> dict:
    folder = ROOT / target / arm
    folder.mkdir(parents=True)
    tpr = INPUTS / f"{target}.tpr"
    core = CANDIDATE / "build/lib/libgromacs.so.11.0.0"
    pairlist = CANDIDATE / "plugin/libspiralpairlist-general.so"
    esp = RELEASE / "plugin/libspiralesp-release-rebuild.so"
    script = Path(__file__).resolve()
    spec = json.loads(TEMPLATE.read_text())
    command = spec["command"]
    replace_option(command, "-c", "0")
    replace_option(command, "-s", str(tpr))
    replace_option(command, "-deffnm", str(folder / "run"))
    replace_option(command, "-nsteps", str(STEPS))
    replace_option(command, "-resetstep", str(RESET))
    replace_option(command, "-gpu_id", "0")

    env = spec["environment"]
    old_paths = [part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part]
    wanted = [str(CANDIDATE / "build/lib"), str(CUDA_LIB), str(RELEASE / "build/lib")]
    env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(wanted + old_paths))
    env["SPIRAL_GPU_NATIVE"] = "1"
    env["SPIRAL_GPU_NATIVE_DIR"] = str(folder)
    env["SPIRAL_GPU_SHORT_HERMITE"] = "1"
    env["SPIRAL_GPU_SHORT_SPECIALIZED"] = "1"
    env["SPIRAL_GPU_SHORT_TABLE_DUMP"] = str(folder / "local-table.f32")
    env["SPIRAL_MD_GPU_FULL_LIST_PROFILE"] = "1"
    if arm == "on":
        env["SPIRAL_MD_GPU_FULL_LIST"] = "1"
    else:
        env.pop("SPIRAL_MD_GPU_FULL_LIST", None)

    spec.update(
        {
            "task_id": f"general-pairlist-{target}-{arm}-screen-a",
            "command": command,
            "cwd": str(folder),
            "stdout_path": str(folder / "mdrun.stdout"),
            "stderr_path": str(folder / "mdrun.stderr"),
            "lock_path": "/home/ubuntu/spiral-md-targets/.gpu0.lock",
            "inputs": [
                {"path": str(path), "sha256": sha256(path)}
                for path in (script, RUNNER, tpr, Path(command[3]), core, esp, pairlist, POLICY)
            ],
            "expected_outputs": [
                str(folder / "run.log"),
                str(folder / "run.edr"),
                str(folder / "run.gro"),
                str(folder / "native-1.json"),
                str(folder / f"native-{STEPS + 1}.json"),
                str(folder / "local-table.f32"),
            ],
        }
    )
    spec_path = folder / "spec.json"
    receipt_path = folder / "receipt.json"
    write_new(spec_path, spec)
    subprocess.run(
        ["/usr/bin/python3", str(RUNNER), "--spec", str(spec_path), "--receipt", str(receipt_path)],
        check=True,
        timeout=1200,
    )

    receipt = json.loads(receipt_path.read_text())
    if receipt["status"] != "PASS":
        raise RuntimeError(f"stable runner failed: {target} {arm}")
    log = (folder / "run.log").read_text(errors="replace")
    stderr = (folder / "mdrun.stderr").read_text(errors="replace")
    for marker in (
        "Finished mdrun",
        "PME tasks will do all aspects on the GPU",
        "PP task will update and constrain coordinates on the GPU",
        "Using GPU 8x4 nonbonded short-range kernels",
    ):
        if marker not in log:
            raise RuntimeError(f"missing runtime marker {marker!r}: {target} {arm}")
    if re.search(r"Constraint error|can not be settled|\bnan\b", log, re.I):
        raise RuntimeError(f"physical stability marker failed: {target} {arm}")
    rates = re.findall(r"^Performance:\s+([0-9.]+)", log, re.M)
    if len(rates) != 1:
        raise RuntimeError(f"performance line count is {len(rates)}: {target} {arm}")
    active_count = stderr.count("Spiral-MD general GPU full list active:")
    fallback_count = stderr.count("Spiral-MD GPU full list fell back to GROMACS:")
    if arm == "on" and (active_count != 1 or fallback_count != 0):
        raise RuntimeError(f"candidate marker failed: {target}")
    if arm == "off" and (active_count != 0 or fallback_count != 0):
        raise RuntimeError(f"baseline marker failed: {target}")
    profile_rows = []
    for line in stderr.splitlines():
        if not line.startswith("Spiral-MD pairlist profile:"):
            continue
        fields = {}
        for item in line.split(":", 1)[1].strip().split():
            key, value = item.split("=", 1)
            fields[key] = int(value) if key == "call" else float(value)
        profile_rows.append(fields)
    if arm == "on" and not profile_rows:
        raise RuntimeError(f"missing pairlist profile rows: {target}")
    steady = profile_rows[1:] if len(profile_rows) > 1 else profile_rows
    profile_medians = {
        key: statistics.median(row[key] for row in steady)
        for key in steady[0]
        if key != "call"
    } if steady else {}
    return {
        "target": target,
        "arm": arm,
        "ns_day": float(rates[0]),
        "steps": STEPS,
        "tpr_sha256": sha256(tpr),
        "core_sha256": sha256(core),
        "pairlist_plugin_sha256": sha256(pairlist),
        "active_count": active_count,
        "fallback_count": fallback_count,
        "receipt_sha256": sha256(receipt_path),
        "log_sha256": sha256(folder / "run.log"),
        "stderr_sha256": sha256(folder / "mdrun.stderr"),
        "pairlist_profile_calls": len(profile_rows),
        "pairlist_profile_steady_median_ms": profile_medians,
    }


def main() -> None:
    if ROOT.exists():
        raise RuntimeError(f"screen root already exists: {ROOT}")
    ROOT.mkdir()
    for target in TARGETS:
        if not (INPUTS / f"{target}.tpr").is_file():
            raise RuntimeError(f"missing performance TPR: {target}")
    state = {
        "schema": "spiral.md.gpu-pairlist-residency-profile/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": "V100-8",
        "scope": "Two-hard-target 10k-step promoted-candidate stage profile; diagnostic only",
        "sequence": [{"target": target, "arms": ["on"]} for target in TARGETS],
        "steps_per_arm": STEPS,
        "production_modified": False,
        "results": [],
    }
    write_new(ROOT / "contract.json", state)
    try:
        for target in TARGETS:
            after = run_arm(target, "on")
            row = {"target": target, "on": after}
            state["results"].append(row)
            print(json.dumps(row, indent=2), flush=True)
        state["status"] = "PROFILE_COMPLETE"
        state["completed_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        state["status"] = "FAILED"
        state["error"] = repr(error)
        raise
    finally:
        write_new(ROOT / "result.json", state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    main()
