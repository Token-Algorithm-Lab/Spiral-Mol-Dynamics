#!/usr/bin/env python3
"""Pair the current Spiral-MD build with stock GROMACS 2026.3 on V100-8."""

from __future__ import annotations

import argparse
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
ROOT = PORT / "spiral-vs-stock-five-target-abba-a"
INPUTS = AUDIT / "spiral-md-gpu-pairlist-port-20261015-v1008-a/five-target-performance-inputs-nst100"
STOCK_INPUTS = AUDIT / "five-target-native-gpu-paired-20261004-a"
STOCK_RUNTIME = HOME / "spiral-fcrn-profile-20260923/opt/gromacs-2026.3-cuda"
RUNNER = AUDIT / "hardware-single-20260928/stable_eval_runner.py"
POLICY = AUDIT / "spiral-md-short-hermite-20261014/error_policy_20261004_v3.json"
CUDA_LIB = HOME / "opt/spiral-cuda-12.3/targets/x86_64-linux/lib"
TEMPLATES = {
    "stock": RELEASE / "equal-error-abba-five-target-rebuild-b/3ptb/3ptb-pair-1-stock.spec.json",
    "spiral": RELEASE / "equal-error-abba-five-target-rebuild-b/3ptb/3ptb-pair-2-spiral.spec.json",
}
ASSIGNMENTS = {
    "3ptb": {"gpu": 0, "cpu": 0},
    "1s3v": {"gpu": 1, "cpu": 1},
    "1of6": {"gpu": 2, "cpu": 2},
    "1hsg": {"gpu": 3, "cpu": 3},
    "9nwy": {"gpu": 4, "cpu": 20},
}
TPR_HASHES = {
    "3ptb": ("d1627272da5e5951c8c32b52334797d287f9759dfea57664197255484133b180",
             "caab2af5f8ea87d278e81f447c970412ae664c889aaaeed6ea1b92e871a42033"),
    "1s3v": ("93064b40dfa224e23ab2a08ede7557049f1eabb6e704df497cc7e2a94e830e6f",
             "45b6b2d33446e5486a9e2b124839ce7fd9a654df4c1b2f8e88a7513b755258e6"),
    "1of6": ("60159c29a699788867e16da1e97c4c3a636e247df3476dd8ad6b0326fa6bd0f1",
             "b1ec5e9f6bf30001356b0ca7cc4b809730fe47a17ee93dfe81acfe6d4c227989"),
    "1hsg": ("5c6fa0d426881f682fd2675316630d6d6368a9fd7fa450e8e741870afb32c969",
             "46efb60f25dafdd410c0c158476225a7e429049a40007cac3ba920ebe873c41e"),
    "9nwy": ("b891d85c3e08c5bfc50bc90c388ced988678fbc0ee9d61a2977017561fddf90b",
             "4d671c2f86a4831c8d4a29ed2559117ad1184c1056e0a6fdb2d43281c1ef91f8"),
}
BUILD_HASHES = {
    STOCK_RUNTIME / "bin/gmx": "f255bd8e9dc3046639d3f304dd18d6eadf4f051ced085e6c51c9ce69a1729c1a",
    STOCK_RUNTIME / "lib/libgromacs.so.11.0.0": "8e3912963f00f0a00555c56fb2fd4b1b1379ac70918fa302d5c403570101be92",
    CANDIDATE / "build/lib/libgromacs.so.11.0.0": "f05073468fd05ec0f35c41f07c920149466b688014cd3e804823d740cc08cc0b",
    CANDIDATE / "plugin/libspiralpairlist-general.so": "611551e606c09855e1f6536af6e7dd341fde0c875ba4be325e9084461430b9e1",
    RELEASE / "plugin/libspiralesp-release-rebuild.so": "d35f425643357c504329d243148cf2fb2eb7c7710ccbd1bed1f816aec9b4b5b5",
}
SEQUENCE = ("stock-a", "spiral-a", "spiral-b", "stock-b")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def option(command: list[str], name: str, value: str) -> None:
    if name in command:
        command[command.index(name) + 1] = value
    else:
        command.extend((name, value))


def tpr_for(target: str, engine: str) -> Path:
    if engine == "stock":
        return STOCK_INPUTS / target / "stock-dynamics.tpr"
    return INPUTS / f"{target}.tpr"


def preflight() -> None:
    for path, expected in BUILD_HASHES.items():
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"build identity changed: {path}: {actual}")
    for target, expected in TPR_HASHES.items():
        for engine, digest in zip(("stock", "spiral"), expected):
            path = tpr_for(target, engine)
            if sha256(path) != digest:
                raise RuntimeError(f"TPR identity changed: {path}")
    for engine, executable in (
        ("stock", STOCK_RUNTIME / "bin/gmx"),
        ("spiral", RELEASE / "build/bin/gmx"),
    ):
        spec = json.loads(TEMPLATES[engine].read_text())
        env = spec["environment"]
        if engine == "spiral":
            old = [part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part]
            wanted = [str(CANDIDATE / "build/lib"), str(CUDA_LIB), str(RELEASE / "build/lib")]
            env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(wanted + old))
        result = subprocess.run(
            [str(executable), "--version"], env=env,
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True,
        )
        if "GROMACS version:     2026.3" not in result.stdout:
            raise RuntimeError(f"wrong {engine} GROMACS version")
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    ).stdout.strip()
    if apps and "No running processes found" not in apps:
        raise RuntimeError(f"GPU compute processes present before launch: {apps}")


def run_arm(target: str, label: str, steps: int, reset: int, parent: Path) -> dict:
    engine = label.split("-")[0]
    assignment = ASSIGNMENTS[target]
    folder = parent / target / label
    folder.mkdir(parents=True)
    tpr = tpr_for(target, engine)
    spec = json.loads(TEMPLATES[engine].read_text())
    command = spec["command"]
    option(command, "-c", str(assignment["cpu"]))
    option(command, "-s", str(tpr))
    option(command, "-deffnm", str(folder / "run"))
    option(command, "-nsteps", str(steps))
    option(command, "-resetstep", str(reset))
    option(command, "-gpu_id", "0")
    option(command, "-nstlist", "100")
    env = spec["environment"]
    env["CUDA_VISIBLE_DEVICES"] = str(assignment["gpu"])
    inputs = [Path(__file__).resolve(), RUNNER, tpr]
    expected = [folder / f"run.{suffix}" for suffix in ("log", "edr", "gro")]
    if engine == "stock":
        inputs += [STOCK_RUNTIME / "bin/gmx", STOCK_RUNTIME / "lib/libgromacs.so.11.0.0"]
        for key in list(env):
            if key.startswith("SPIRAL_"):
                del env[key]
    else:
        old = [part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part]
        wanted = [str(CANDIDATE / "build/lib"), str(CUDA_LIB), str(RELEASE / "build/lib")]
        env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(wanted + old))
        env.update({
            "SPIRAL_GPU_NATIVE": "1",
            "SPIRAL_GPU_NATIVE_DIR": str(folder),
            "SPIRAL_GPU_SHORT_HERMITE": "1",
            "SPIRAL_GPU_SHORT_SPECIALIZED": "1",
            "SPIRAL_GPU_SHORT_TABLE_DUMP": str(folder / "local-table.f32"),
            "SPIRAL_MD_GPU_FULL_LIST": "1",
        })
        inputs += [RELEASE / "build/bin/gmx", CANDIDATE / "build/lib/libgromacs.so.11.0.0",
                   CANDIDATE / "plugin/libspiralpairlist-general.so",
                   RELEASE / "plugin/libspiralesp-release-rebuild.so", POLICY]
        expected += [folder / "native-1.json", folder / f"native-{steps + 1}.json",
                     folder / "local-table.f32"]
    spec.update({
        "task_id": f"stock-spiral-{target}-{label}-{steps}-v1008-a",
        "command": command,
        "cwd": str(folder),
        "lock_path": f"/home/ubuntu/spiral-md-targets/.gpu{assignment['gpu']}.lock",
        "stdout_path": str(folder / "mdrun.stdout"),
        "stderr_path": str(folder / "mdrun.stderr"),
        "inputs": [{"path": str(path), "sha256": sha256(path)} for path in inputs],
        "expected_outputs": [str(path) for path in expected],
    })
    write_new(folder / "spec.json", spec)
    subprocess.run(["/usr/bin/python3", str(RUNNER), "--spec", str(folder / "spec.json"),
                    "--receipt", str(folder / "receipt.json")], check=True, timeout=1800)
    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt["status"] != "PASS":
        raise RuntimeError(f"runner failed: {target} {label}")
    log = (folder / "run.log").read_text(errors="replace")
    stdout = (folder / "mdrun.stdout").read_text(errors="replace")
    stderr = (folder / "mdrun.stderr").read_text(errors="replace")
    combined = log + stdout + stderr
    for marker in ("Finished mdrun", "PME tasks will do all aspects on the GPU",
                   "PP task will update and constrain coordinates on the GPU"):
        if marker not in combined:
            raise RuntimeError(f"missing {marker!r}: {target} {label}")
    if re.search(r"Constraint error|can not be settled|\bnan\b|LINCS WARNING", combined, re.I):
        raise RuntimeError(f"unstable dynamics: {target} {label}")
    active = combined.count("Spiral-MD general GPU full list active:")
    fallback = combined.count("Spiral-MD GPU full list fell back to GROMACS:")
    if engine == "spiral" and (active != 1 or fallback):
        raise RuntimeError(f"Spiral full-list marker mismatch: {target} {label}: {active}/{fallback}")
    if engine == "stock" and (active or fallback or "SPIRAL native" in combined):
        raise RuntimeError(f"stock path contaminated: {target} {label}")
    rates = re.findall(r"^Performance:\s+([0-9.]+)", log, re.M)
    if len(rates) != 1:
        raise RuntimeError(f"performance line mismatch: {target} {label}: {rates}")
    row = {
        "target": target, "label": label, "engine": engine, "assignment": assignment,
        "ns_day": float(rates[0]), "steps": steps, "tpr_sha256": sha256(tpr),
        "receipt_sha256": sha256(folder / "receipt.json"),
        "log_sha256": sha256(folder / "run.log"),
        "stdout_sha256": sha256(folder / "mdrun.stdout"),
        "stderr_sha256": sha256(folder / "mdrun.stderr"),
    }
    print(f"ARM_COMPLETE {target} {label} {row['ns_day']:.3f} ns/day", flush=True)
    return row


def canary() -> None:
    preflight()
    ROOT.mkdir()
    rows = [run_arm("3ptb", engine, 5000, 500, ROOT / "canary")
            for engine in ("stock", "spiral")]
    write_new(ROOT / "canary.json", {"status": "PASS", "rows": rows})
    print("CANARY_PASS", flush=True)


def run_target(target: str) -> dict:
    rows = [run_arm(target, label, 50000, 5000, ROOT / "pairs") for label in SEQUENCE]
    rates = {engine: statistics.mean(row["ns_day"] for row in rows if row["engine"] == engine)
             for engine in ("stock", "spiral")}
    result = {"target": target, "rows": rows, "rates_ns_day": rates,
              "spiral_over_stock": rates["spiral"] / rates["stock"]}
    write_new(ROOT / "pairs" / target / "result.json", result)
    print(f"TARGET_COMPLETE {target} {result['spiral_over_stock']:.6f}x", flush=True)
    return result


def benchmark() -> None:
    if json.loads((ROOT / "canary.json").read_text())["status"] != "PASS":
        raise RuntimeError("canary has not passed")
    preflight()
    (ROOT / "pairs").mkdir()
    state = {
        "schema": "spiral.md.spiral-stock-five-target-abba/v1",
        "status": "RUNNING", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Five target-isolated V100-SXM2 50k-step stock/Spiral/Spiral/stock ABBA pairs",
        "sequence": SEQUENCE, "assignments": ASSIGNMENTS, "steps_per_arm": 50000,
        "resetstep": 5000, "nstlist_requested": 100,
        "stock_version": "unmodified GROMACS 2026.3",
        "spiral_build": "2026.3 dynamic-width GPU final-pairlist candidate",
        "error_policy": str(POLICY), "results": [],
    }
    write_new(ROOT / "contract.json", state)
    try:
        with ThreadPoolExecutor(max_workers=len(ASSIGNMENTS)) as pool:
            futures = {pool.submit(run_target, target): target for target in ASSIGNMENTS}
            for future in as_completed(futures):
                state["results"].append(future.result())
        state["results"].sort(key=lambda row: list(ASSIGNMENTS).index(row["target"]))
        ratios = [row["spiral_over_stock"] for row in state["results"]]
        state["geometric_mean_spiral_over_stock"] = math.prod(ratios) ** (1 / len(ratios))
        state["minimum_ratio"] = min(ratios)
        state["maximum_ratio"] = max(ratios)
        state["status"] = "ABBA_COMPLETE"
        state["completed_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        state["status"] = "FAILED"
        state["error"] = repr(error)
        raise
    finally:
        write_new(ROOT / "result.json", state)
    print(json.dumps({"status": state["status"],
                      "geometric_mean_spiral_over_stock": state["geometric_mean_spiral_over_stock"],
                      "rows": [{"target": row["target"], **row["rates_ns_day"],
                                "ratio": row["spiral_over_stock"]} for row in state["results"]]},
                     indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("canary", "benchmark"))
    args = parser.parse_args()
    {"canary": canary, "benchmark": benchmark}[args.action]()
