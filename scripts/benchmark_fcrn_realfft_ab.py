"""One FcRn A/B: identical core/plugin, complex vs real FFT."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


BASE = Path("/home/ubuntu/spiral-esp-audit/esp-native-short-20260924")
GMX = BASE / "build/bin/gmx"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_state(gpu):
    status = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
        "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True).strip()
    apps = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
        "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True).strip()
    fields = [item.strip() for item in status.split(",")]
    if int(fields[0]) != gpu or int(fields[2]) > 16 or apps:
        raise RuntimeError(f"GPU {gpu} occupied: {status}; {apps}")
    return {"index": gpu, "uuid": fields[1], "memory_mib": int(fields[2]),
            "utilization_percent": int(fields[3]), "compute_apps": apps}


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main(args):
    build, output = args.build.resolve(), args.output.resolve()
    tpr = args.tpr.resolve()
    if (args.stage and args.steps != 200) or (not args.stage and args.steps != 5000):
        raise ValueError("Use 200 steps for stage timing or 5000 for throughput")
    for path in (GMX, tpr, build / "libgromacs.so.11", build / "libspiralesp.so",
                 build / "libmuparser.so.2"):
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=False)
    library_path = f"{build}:{BASE / 'build/lib'}"
    links = subprocess.check_output(["ldd", str(GMX)], env={**os.environ,
        "LD_LIBRARY_PATH": library_path}, text=True)
    for name in ("libgromacs.so.11", "libspiralesp.so", "libmuparser.so.2"):
        if str(build / name) not in links:
            raise RuntimeError("Unexpected library: " + name)
    report = {"status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "FcRn 200-step PME CUDA events" if args.stage else
                 "FcRn complete 5000-step mdrun, same core/plugin/TPR/V100/CPU; real FFT opt-in only",
        "configuration": {"gpu": args.gpu, "cpu": args.cpu, "steps": args.steps,
            "tpr_sha256": sha(tpr), "core_sha256": sha(build / "libgromacs.so.11"),
            "plugin_sha256": sha(build / "libspiralesp.so"), "gmx_sha256": sha(GMX)},
        "preflight": {"gpu": gpu_state(args.gpu), "uptime": subprocess.check_output(
            ["uptime"], text=True).strip()}, "rows": []}
    path = output / "report.json"
    save(path, report)
    try:
        for mode in (("real", "complex") if args.reverse else ("complex", "real")):
            folder = output / mode
            folder.mkdir()
            before = gpu_state(args.gpu)
            env = {k: v for k, v in os.environ.items() if not k.startswith(
                ("GMX_", "SPIRAL_", "OMP_", "KMP_", "GOMP_", "MKL_"))}
            env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="1",
                OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE", OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1", GMX_MAXBACKUP="-1",
                GMXLIB=str(BASE / "source/share/top"), LD_LIBRARY_PATH=library_path,
                SPIRAL_GPU_NATIVE="1", SPIRAL_GPU_SHORT_RANGE="1",
                SPIRAL_GPU_MD_EXPERIMENT="1", SPIRAL_GPU_FCRN_EXPERIMENT="1",
                SPIRAL_GPU_NATIVE_DIR=str(folder), SPIRAL_GPU_AUDIT_DIR=str(folder),
                SPIRAL_GPU_FAST_WRAP="1")
            if args.stage:
                env["SPIRAL_GPU_STAGE_TIMING"] = "1"
            else:
                env["SPIRAL_GPU_BENCHMARK_STEPS"] = str(args.steps)
            if mode == "real":
                env["SPIRAL_GPU_REAL_FFT"] = "1"
            command = ["taskset", "-c", str(args.cpu), str(GMX), "mdrun", "-s", str(tpr),
                "-deffnm", str(folder / "run"), "-nsteps", str(args.steps), "-ntmpi", "1",
                "-ntomp", "1", "-nb", "gpu", "-pme", "gpu", "-bonded", "gpu",
                "-update", "gpu", "-gpu_id", "0", "-pin", "off", "-notunepme"]
            started = time.monotonic()
            stdout = folder / "mdrun.stdout.log"
            with stdout.open("w") as stream:
                result = subprocess.run(command, cwd=folder, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=600)
            wall = time.monotonic() - started
            text = stdout.read_text(errors="replace")
            log = (folder / "run.log").read_text(errors="replace")
            if result.returncode or "Finished mdrun" not in log or "LINCS WARNING" in text + log:
                raise RuntimeError(f"Incomplete {mode} mdrun: {text[-4000:]} {log[-2000:]}")
            if ("SPIRAL native real-FFT enabled" in text) != (mode == "real"):
                raise RuntimeError("Real-FFT plugin marker mismatch: " + mode)
            receipt = folder / f"native-{args.steps + 1}.json"
            data = json.loads(receipt.read_text())
            if data.get("frame") != args.steps + 1 or data.get("configured_step_limit") != args.steps:
                raise RuntimeError("Native lifecycle receipt mismatch: " + mode)
            performance = re.search(r"Performance:\s+([\d.]+)", text)
            if not performance:
                raise RuntimeError("Missing GROMACS ns/day: " + mode)
            row = {"mode": mode, "ns_day": float(performance.group(1)),
                "process_wall_seconds": wall, "gpu_before": before,
                "gpu_after": gpu_state(args.gpu), "command": command,
                "native_receipt_sha256": sha(receipt), "stdout_sha256": sha(stdout),
                "run_log_sha256": sha(folder / "run.log")}
            if args.stage:
                row["stage_ms"] = data.get("stage_timing")
                if not row["stage_ms"] or row["stage_ms"].get("samples", 0) < args.steps:
                    raise RuntimeError("Missing CUDA event timing: " + mode)
            report["rows"].append(row)
            save(path, report)
            print(json.dumps({"mode": mode, "ns_day": row["ns_day"],
                              "stage_ms": row.get("stage_ms")}), flush=True)
        speeds = {row["mode"]: row["ns_day"] for row in report["rows"]}
        report["real_over_complex"] = speeds["real"] / speeds["complex"]
        report["status"] = "complete"
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        save(path, report)
        print(json.dumps({"real_over_complex": report["real_over_complex"]}), flush=True)
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save(path, report)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--tpr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    main(parser.parse_args())
