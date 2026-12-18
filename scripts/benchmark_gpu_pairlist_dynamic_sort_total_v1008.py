#!/usr/bin/env python3
"""Measure the total dynamic-sort pairlist gain with five isolated ABBA pairs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess


HOME = Path("/home/ubuntu")
AUDIT = HOME / "spiral-esp-audit"
RELEASE = AUDIT / "spiral-md-release-rebuild-20261011-a"
PORT = AUDIT / "spiral-md-pairlist-dynamic-sort-release-20261015-v1008-a"
CANDIDATE = PORT / "candidate-build-dynamic-sort-release-a"
INPUTS = AUDIT / "spiral-md-gpu-pairlist-port-20261015-v1008-a/five-target-performance-inputs-nst100"
ROOT = PORT / "five-target-total-abba-a"
RUNNER = AUDIT / "hardware-single-20260928/stable_eval_runner.py"
POLICY = AUDIT / "spiral-md-short-hermite-20261014/error_policy_20261004_v3.json"
TEMPLATE = RELEASE / (
    "equal-error-abba-five-target-rebuild-b/3ptb/3ptb-pair-2-spiral.spec.json"
)
CUDA_LIB = HOME / "opt/spiral-cuda-12.3/targets/x86_64-linux/lib"
ASSIGNMENTS = {
    "3ptb": {"gpu": 0, "cpu": 0},
    "1s3v": {"gpu": 1, "cpu": 1},
    "1of6": {"gpu": 2, "cpu": 2},
    "1hsg": {"gpu": 3, "cpu": 3},
    "9nwy": {"gpu": 4, "cpu": 20},
}
SEQUENCE = ("off-a", "on-a", "on-b", "off-b")
STEPS = 50000
RESET = 5000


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


def run_arm(target: str, label: str, gpu: int, cpu: int) -> dict:
    arm = label.split("-")[0]
    folder = ROOT / target / label
    folder.mkdir(parents=True)
    tpr = INPUTS / f"{target}.tpr"
    core = CANDIDATE / "build/lib/libgromacs.so.11.0.0"
    pairlist = CANDIDATE / "plugin/libspiralpairlist-general.so"
    esp = RELEASE / "plugin/libspiralesp-release-rebuild.so"
    script = Path(__file__).resolve()
    spec = json.loads(TEMPLATE.read_text())
    command = spec["command"]
    replace_option(command, "-c", str(cpu))
    replace_option(command, "-s", str(tpr))
    replace_option(command, "-deffnm", str(folder / "run"))
    replace_option(command, "-nsteps", str(STEPS))
    replace_option(command, "-resetstep", str(RESET))
    # Expose one physical device per process and address it as logical GPU 0.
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
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if arm == "on":
        env["SPIRAL_MD_GPU_FULL_LIST"] = "1"
    else:
        env.pop("SPIRAL_MD_GPU_FULL_LIST", None)

    spec.update(
        {
            "task_id": f"dynamic-sort-total-{target}-{label}-abba-a",
            "command": command,
            "cwd": str(folder),
            "stdout_path": str(folder / "mdrun.stdout"),
            "stderr_path": str(folder / "mdrun.stderr"),
            "lock_path": f"/home/ubuntu/spiral-md-targets/.gpu{gpu}.lock",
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
        timeout=1800,
    )
    receipt = json.loads(receipt_path.read_text())
    if receipt["status"] != "PASS":
        raise RuntimeError(f"stable runner failed: {target} {label}")
    log = (folder / "run.log").read_text(errors="replace")
    stderr = (folder / "mdrun.stderr").read_text(errors="replace")
    for marker in (
        "Finished mdrun",
        "PME tasks will do all aspects on the GPU",
        "PP task will update and constrain coordinates on the GPU",
        "Using GPU 8x4 nonbonded short-range kernels",
    ):
        if marker not in log:
            raise RuntimeError(f"missing runtime marker {marker!r}: {target} {label}")
    if re.search(r"Constraint error|can not be settled|\bnan\b", log, re.I):
        raise RuntimeError(f"physical stability marker failed: {target} {label}")
    rates = re.findall(r"^Performance:\s+([0-9.]+)", log, re.M)
    if len(rates) != 1:
        raise RuntimeError(f"performance line count is {len(rates)}: {target} {label}")
    active_count = stderr.count("Spiral-MD general GPU full list active:")
    fallback_count = stderr.count("Spiral-MD GPU full list fell back to GROMACS:")
    if arm == "on" and (active_count != 1 or fallback_count != 0):
        raise RuntimeError(f"candidate marker failed: {target} {label}")
    if arm == "off" and (active_count != 0 or fallback_count != 0):
        raise RuntimeError(f"baseline marker failed: {target} {label}")
    return {
        "label": label,
        "arm": arm,
        "gpu": gpu,
        "cpu": cpu,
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
    }


def run_target(target: str, assignment: dict) -> dict:
    timing = [
        run_arm(target, label, assignment["gpu"], assignment["cpu"])
        for label in SEQUENCE
    ]
    rates = {
        arm: statistics.mean(row["ns_day"] for row in timing if row["arm"] == arm)
        for arm in ("off", "on")
    }
    result = {
        "target": target,
        "assignment": assignment,
        "timing": timing,
        "rates_ns_day": rates,
        "on_over_off": rates["on"] / rates["off"],
    }
    result["change_percent"] = (result["on_over_off"] - 1.0) * 100.0
    write_new(ROOT / target / "result.json", result)
    print(
        f"TARGET_COMPLETE {target} off={rates['off']:.6f} on={rates['on']:.6f} "
        f"change={result['change_percent']:.6f}%",
        flush=True,
    )
    return result


def main() -> None:
    if ROOT.exists():
        raise RuntimeError(f"benchmark root already exists: {ROOT}")
    ROOT.mkdir()
    for target in ASSIGNMENTS:
        if not (INPUTS / f"{target}.tpr").is_file():
            raise RuntimeError(f"missing performance TPR: {target}")
    state = {
        "schema": "spiral.md.dynamic-width-sort-total-abba/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": "V100-8",
        "scope": "Five device-isolated 50k-step dynamic-sort pairlist on/off ABBA benchmarks",
        "sequence": list(SEQUENCE),
        "steps_per_arm": STEPS,
        "assignments": ASSIGNMENTS,
        "production_modified": False,
        "results": [],
    }
    write_new(ROOT / "contract.json", state)
    try:
        with ThreadPoolExecutor(max_workers=len(ASSIGNMENTS)) as executor:
            futures = {
                executor.submit(run_target, target, assignment): target
                for target, assignment in ASSIGNMENTS.items()
            }
            for future in as_completed(futures):
                state["results"].append(future.result())
        state["results"].sort(key=lambda row: list(ASSIGNMENTS).index(row["target"]))
        ratios = [row["on_over_off"] for row in state["results"]]
        state["geometric_mean_on_over_off"] = math.prod(ratios) ** (1.0 / len(ratios))
        state["geometric_mean_change_percent"] = (
            state["geometric_mean_on_over_off"] - 1.0
        ) * 100.0
        state["minimum_change_percent"] = min(row["change_percent"] for row in state["results"])
        state["maximum_change_percent"] = max(row["change_percent"] for row in state["results"])
        state["positive_targets"] = sum(ratio > 1.0 for ratio in ratios)
        state["status"] = "ABBA_COMPLETE"
        state["completed_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        state["status"] = "FAILED"
        state["error"] = repr(error)
        raise
    finally:
        write_new(ROOT / "result.json", state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
