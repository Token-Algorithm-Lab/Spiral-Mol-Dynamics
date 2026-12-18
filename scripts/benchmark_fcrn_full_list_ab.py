"""Crossed FcRn 5000-step A/B for native versus GPU-built final pair lists."""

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
EXPECTED_TPR = "2b99b5095b03188e7a524886f4a86abe503489227c94993e228b3fc3afe193d1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_state(gpu):
    status = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
        "--query-gpu=index,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True).strip()
    apps = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
        "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True).strip()
    fields = [part.strip() for part in status.split(",")]
    if int(fields[0]) != gpu or int(fields[2]) > 16 or apps:
        raise RuntimeError(f"GPU {gpu} occupied: {status}; {apps}")
    return {"index": gpu, "uuid": fields[1], "memory_mib": int(fields[2]),
            "utilization_percent": int(fields[3]), "compute_apps": apps}


def save(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main(args):
    build, tpr, output = args.build.resolve(), args.tpr.resolve(), args.output.resolve()
    for path in (GMX, tpr, build / "libgromacs.so.11", build / "libspiralesp.so",
                 build / "libspiralpairlist.so", build / "libmuparser.so.2"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if sha(tpr) != EXPECTED_TPR:
        raise ValueError("FcRn p6/72 benchmark TPR hash changed")
    before = gpu_state(args.gpu)
    output.mkdir(parents=True, exist_ok=False)
    library_path = f"{build}:{BASE / 'build/lib'}"
    links = subprocess.check_output(["ldd", str(GMX)], env={**os.environ,
        "LD_LIBRARY_PATH": library_path}, text=True)
    for name in ("libgromacs.so.11", "libspiralesp.so", "libspiralpairlist.so",
                 "libmuparser.so.2"):
        if str(build / name) not in links:
            raise RuntimeError("Unexpected library resolution: " + name)
    report = {"status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "FcRn complete 5000-step MD; same binary/ESP/TPR/V100/CPU; full GPU list opt-in only",
        "configuration": {"gpu": args.gpu, "cpu": args.cpu, "steps": 5000,
            "tpr_sha256": sha(tpr), "gmx_sha256": sha(GMX),
            "core_sha256": sha(build / "libgromacs.so.11"),
            "esp_sha256": sha(build / "libspiralesp.so"),
            "pairlist_sha256": sha(build / "libspiralpairlist.so")},
        "preflight": {"gpu": before, "uptime": subprocess.check_output(
            ["uptime"], text=True).strip()}, "rows": []}
    report_path = output / "report.json"
    save(report_path, report)
    try:
        for mode in (("gpu_list", "native_list") if args.reverse
                     else ("native_list", "gpu_list")):
            folder = output / mode
            folder.mkdir()
            state = gpu_state(args.gpu)
            env = {key: value for key, value in os.environ.items() if not key.startswith(
                ("GMX_", "SPIRAL_", "OMP_", "KMP_", "GOMP_", "MKL_"))}
            env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="1",
                OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE", OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1", GMX_MAXBACKUP="-1",
                GMXLIB=str(BASE / "source/share/top"), LD_LIBRARY_PATH=library_path,
                SPIRAL_GPU_NATIVE="1", SPIRAL_GPU_SHORT_RANGE="1",
                SPIRAL_GPU_MD_EXPERIMENT="1", SPIRAL_GPU_FCRN_EXPERIMENT="1",
                SPIRAL_GPU_NATIVE_DIR=str(folder), SPIRAL_GPU_AUDIT_DIR=str(folder),
                SPIRAL_GPU_FAST_WRAP="1", SPIRAL_GPU_BENCHMARK_STEPS="5000")
            if mode == "gpu_list":
                env["SPIRAL_MD_GPU_FULL_LIST"] = "1"
            command = ["taskset", "-c", str(args.cpu), str(GMX), "mdrun", "-s", str(tpr),
                "-deffnm", str(folder / "run"), "-nsteps", "5000", "-ntmpi", "1",
                "-ntomp", "1", "-nb", "gpu", "-pme", "gpu", "-bonded", "gpu",
                "-update", "gpu", "-gpu_id", "0", "-pin", "off", "-notunepme"]
            started = time.monotonic()
            stdout = folder / "mdrun.stdout.log"
            with stdout.open("w") as stream:
                result = subprocess.run(command, cwd=folder, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=600)
            wall = time.monotonic() - started
            text = stdout.read_text(errors="replace")
            log = (folder / "run.log").read_text(errors="replace") if (folder / "run.log").exists() else ""
            if result.returncode or "Finished mdrun" not in log or "LINCS WARNING" in text + log:
                raise RuntimeError(f"Incomplete {mode} mdrun: {text[-4000:]} {log[-2000:]}")
            if ("Spiral-MD GPU full list active" in text) != (mode == "gpu_list"):
                raise RuntimeError("GPU list marker mismatch: " + mode)
            receipt = folder / "native-5001.json"
            data = json.loads(receipt.read_text())
            if data.get("frame") != 5001 or data.get("configured_step_limit") != 5000:
                raise RuntimeError("Native lifecycle receipt mismatch: " + mode)
            performance = re.search(r"Performance:\s+([\d.]+)", text)
            if not performance:
                raise RuntimeError("Missing GROMACS ns/day: " + mode)
            row = {"mode": mode, "ns_day": float(performance.group(1)),
                "process_wall_seconds": wall, "gpu_before": state,
                "gpu_after": gpu_state(args.gpu), "command": command,
                "native_receipt_sha256": sha(receipt), "stdout_sha256": sha(stdout),
                "run_log_sha256": sha(folder / "run.log")}
            report["rows"].append(row)
            save(report_path, report)
            print(json.dumps({"mode": mode, "ns_day": row["ns_day"],
                              "wall_seconds": wall}), flush=True)
        speeds = {row["mode"]: row["ns_day"] for row in report["rows"]}
        report["gpu_list_over_native_list"] = speeds["gpu_list"] / speeds["native_list"]
        report["status"] = "complete"
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        save(report_path, report)
        print(json.dumps({"gpu_list_over_native_list": report["gpu_list_over_native_list"]}),
              flush=True)
    except Exception as problem:
        report["status"] = "failed"
        report["error"] = str(problem)
        save(report_path, report)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--tpr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", type=int, default=20)
    parser.add_argument("--reverse", action="store_true")
    main(parser.parse_args())
