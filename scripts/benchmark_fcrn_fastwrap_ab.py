"""Paired V100 A/B for the native PME bounded-index fast-wrap specialization."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


ORDER = (("generic", "fast"), ("fast", "generic"), ("generic", "fast"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def call(command, env=None, timeout=30):
    result = subprocess.run([str(item) for item in command], env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=timeout, check=True)
    return result.stdout


def gpu_state(gpu):
    rows = list(csv.reader(call([
        "nvidia-smi", "-i", str(gpu),
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]).splitlines(), skipinitialspace=True))
    if len(rows) != 1 or int(rows[0][0]) != gpu:
        raise RuntimeError("Cannot uniquely identify target GPU")
    apps = call(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=gpu_uuid,pid,process_name",
                 "--format=csv,noheader"]).strip()
    row = rows[0]
    return {"index": int(row[0]), "uuid": row[1], "name": row[2],
            "memory_mib": int(row[3]), "utilization_percent": int(row[4]),
            "compute_apps": apps}


def assert_idle(gpu):
    state = gpu_state(gpu)
    if state["memory_mib"] > 16 or state["compute_apps"]:
        raise RuntimeError("Target GPU is occupied; refusing to run: " + str(state))
    return state


def clean_environment(gpu, build, base, folder, fast, stage_timing, bound):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("GMX_", "SPIRAL_", "OMP_", "KMP_", "GOMP_", "MKL_")):
            env.pop(key)
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE",
        OMP_PROC_BIND="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        GMX_MAXBACKUP="-1", GMXLIB=str(base / "source/share/top"),
        LD_LIBRARY_PATH=f"{build}:{base / 'build/lib'}",
        SPIRAL_GPU_NATIVE="1", SPIRAL_GPU_SHORT_RANGE="1",
        SPIRAL_GPU_MD_EXPERIMENT="1", SPIRAL_GPU_FCRN_EXPERIMENT="1",
        SPIRAL_GPU_NATIVE_DIR=str(folder), SPIRAL_GPU_AUDIT_DIR=str(folder),
    )
    if fast:
        env["SPIRAL_GPU_FAST_WRAP"] = "1"
    if stage_timing:
        env["SPIRAL_GPU_STAGE_TIMING"] = "1"
    if bound is not None:
        env["SPIRAL_GPU_BENCHMARK_STEPS"] = str(bound)
    return env


def write_report(path, report):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def summarize(rows, value):
    paired = []
    for pair in range(1, 4):
        generic = next(row for row in rows if row["pair"] == pair and row["mode"] == "generic")
        fast = next(row for row in rows if row["pair"] == pair and row["mode"] == "fast")
        left, right = value(generic), value(fast)
        paired.append({"pair": pair, "generic": left, "fast": right,
                       "fast_over_generic": right / left})
    ratios = [item["fast_over_generic"] for item in paired]
    return {"pairs": paired, "median_fast_over_generic": statistics.median(ratios),
            "median_change_percent": 100 * (statistics.median(ratios) - 1)}


def main(args):
    if args.gpu != 0:
        raise ValueError("This run is intentionally pinned to V100-4 GPU 0")
    build = args.build.resolve()
    inputs = args.inputs.resolve()
    output = args.output.resolve()
    if args.steps != 5000 or not 1 <= args.stage_steps <= 200:
        raise ValueError("The validated bounds are 5000 throughput steps and at most 200 stage steps")
    output.mkdir(parents=True, exist_ok=False)
    gmx = Path(args.gmx).resolve()
    tpr = inputs / "benchmark-p6-5000.tpr"
    base = Path("/home/ubuntu/spiral-esp-audit/esp-native-short-20260924")
    for path in (gmx, build / "libgromacs.so.11", build / "libspiralesp.so",
                 build / "libmuparser.so.2", tpr):
        if not path.is_file():
            raise FileNotFoundError(path)
    links = call(["ldd", gmx], {**os.environ, "LD_LIBRARY_PATH": f"{build}:{base / 'build/lib'}"})
    for name in ("libgromacs.so.11", "libspiralesp.so", "libmuparser.so.2"):
        if str(build / name) not in links:
            raise RuntimeError("Unexpected runtime resolution for " + name + ":\n" + links)

    report = {
        "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Three crossed single-GPU pairs: native PME generic modulo versus bounded conditional wrap; same core, plugin, TPR, device and pinned CPU.",
        "configuration": {"gpu": args.gpu, "cpu": args.cpu, "stage_steps": args.stage_steps,
                          "throughput_steps": args.steps, "pairs": 3, "tpr_sha256": sha(tpr),
                          "gmx_sha256": sha(gmx), "core_sha256": sha(build / "libgromacs.so.11"),
                          "plugin_sha256": sha(build / "libspiralesp.so"),
                          "mesh": [72, 72, 72], "order": 6, "trajectory_output": False},
        "preflight": {"gpu": assert_idle(args.gpu), "uptime": call(["uptime"]).strip(),
                      "top_cpu_processes": call(["ps", "-u", str(os.getuid()), "-o",
                          "pid,pcpu,comm,args", "--sort=-pcpu"]).splitlines()[:8]},
        "rows": [], "summary": {},
        "limitations": ["Only GPU0 was used; no other GPU was modified.",
                        "CPU was pinned to one logical CPU to limit contention; other CPU workloads may still share the host.",
                        "Three pairs are an engineering A/B, not a long-run statistical claim."],
    }
    report_path = output / "report.json"
    write_report(report_path, report)

    def run_one(group, pair, mode, steps, stage_timing):
        folder = output / f"{group}-pair-{pair}-{mode}"
        folder.mkdir()
        pre = assert_idle(args.gpu)
        env = clean_environment(args.gpu, build, base, folder, mode == "fast",
                                stage_timing, None if group == "stage" else steps)
        command = ["taskset", "-c", str(args.cpu), gmx, "mdrun", "-s", tpr,
                   "-deffnm", folder / "run", "-nsteps", str(steps), "-ntmpi", "1",
                   "-ntomp", "1", "-nb", "gpu", "-pme", "gpu", "-bonded", "gpu",
                   "-update", "gpu", "-gpu_id", "0", "-pin", "off", "-notunepme"]
        started = time.monotonic()
        stdout_path = folder / "mdrun.stdout.log"
        with stdout_path.open("w") as stdout:
            result = subprocess.run([str(item) for item in command], env=env, cwd=folder,
                                    stdout=stdout, stderr=subprocess.STDOUT, text=True,
                                    timeout=600)
        wall = time.monotonic() - started
        text = stdout_path.read_text(errors="replace")
        log_path = folder / "run.log"
        log = log_path.read_text(errors="replace") if log_path.exists() else ""
        if result.returncode or "Finished mdrun" not in log or "LINCS WARNING" in text + log:
            raise RuntimeError(f"Incomplete run {folder}:\n{text[-4000:]}\n{log[-2000:]}")
        marker = "SPIRAL native fast-wrap enabled" in text
        if marker != (mode == "fast"):
            raise RuntimeError("Fast-wrap marker mismatch in " + str(folder))
        receipt_path = folder / f"native-{steps + 1}.json"
        receipt = json.loads(receipt_path.read_text())
        expected_limit = 200 if group == "stage" else steps
        if (receipt.get("frame"), receipt.get("configured_step_limit")) != (
                steps + 1, expected_limit):
            raise RuntimeError("Native receipt mismatch: " + str(receipt_path))
        if f"SPIRAL native destroy: calls={steps + 1} limit={steps + 1} status=0" not in text:
            raise RuntimeError("Native lifecycle did not close cleanly: " + str(folder))
        state = assert_idle(args.gpu)
        row = {"group": group, "pair": pair, "mode": mode, "steps": steps,
               "process_wall_seconds": wall, "gpu_before": pre, "gpu_after": state,
               "command": list(map(str, command)), "native_receipt": receipt,
               "native_receipt_sha256": sha(receipt_path), "stdout_sha256": sha(stdout_path),
               "run_log_sha256": sha(log_path)}
        if group == "stage":
            timing = receipt.get("stage_timing")
            if not timing or timing.get("samples", 0) < steps:
                raise RuntimeError("Missing CUDA event timings in " + str(receipt_path))
            row["stage_ms"] = timing
        else:
            perf = re.search(r"Performance:\s+([\d.]+)", text)
            timing = re.search(r"Time:\s+([\d.]+)\s+([\d.]+)", text)
            if not perf or not timing:
                raise RuntimeError("Missing GROMACS performance summary: " + str(folder))
            row["ns_day"] = float(perf.group(1))
            row["gromacs_core_seconds"] = float(timing.group(1))
            row["gromacs_wall_seconds"] = float(timing.group(2))
        report["rows"].append(row)
        write_report(report_path, report)
        print(json.dumps({"group": group, "pair": pair, "mode": mode,
                          "stage_ms": row.get("stage_ms"), "ns_day": row.get("ns_day")}), flush=True)

    try:
        for pair, order in enumerate(ORDER, 1):
            for mode in order:
                run_one("stage", pair, mode, args.stage_steps, True)
        for pair, order in enumerate(ORDER, 1):
            for mode in order:
                run_one("throughput", pair, mode, args.steps, False)
        stages = [row for row in report["rows"] if row["group"] == "stage"]
        report["summary"]["spread_forward_ms"] = summarize(
            stages, lambda row: row["stage_ms"]["spread_forward_ms_avg"])
        report["summary"]["solve_gather_force_ms"] = summarize(
            stages, lambda row: row["stage_ms"]["solve_gather_force_ms_avg"])
        report["summary"]["throughput_ns_day"] = summarize(
            [row for row in report["rows"] if row["group"] == "throughput"],
            lambda row: row["ns_day"])
        report["status"] = "complete"
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        write_report(report_path, report)
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        write_report(report_path, report)
        raise
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gmx", default="/home/ubuntu/spiral-esp-audit/esp-native-short-20260924/build/bin/gmx")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", type=int, default=3)
    parser.add_argument("--stage-steps", type=int, default=200)
    parser.add_argument("--steps", type=int, default=5000)
    main(parser.parse_args())
