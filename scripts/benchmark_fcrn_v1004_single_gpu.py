"""Paired single-GPU FcRn ESP versus stock PME benchmark on V100-4."""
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


EXPECTED = {
    "runtime/bin/gmx": "c6b40a14ae990f290a36a046030198681b507c20465d37ce07fee88a9b685e3c",
    "runtime/lib/libgromacs.so.11": "2f7a1ac693b6ec845c1cd3e46163c2ee3741f98ef90e269ae5121eea8d5e478a",
    "runtime/lib/libspiralesp.so": "19d00453539aa76dd73285c20e74f99ff9a66c1ddc96a25fa6ca4d83bebaa012",
    "runtime/lib/libmuparser.so.2": "2ec5423d5ae1ec7ffcabfa6c061ead74e05962687aa5a3e6916ca8a8a780f74d",
    "data/esp-p6-72.tpr": "8c1cc9f4270f1ffa8214c737339377f9388c566fefd3ca26f056c0e442d84d89",
    "data/pme-p4-288.tpr": "09e1d7f0a98734fbe5a35462288067ab85844f76a2230122c2d8fa46312e35d4",
}
PLUGIN = Path("/home/ubuntu/spiral-esp-audit/esp-native-p6-benchmark-20260925/libspiralesp.so")
CUDA_LIB = Path("/usr/local/cuda-12.3/targets/x86_64-linux/lib")
GPU_UUID = "GPU-7d0b79b3-af5d-6211-b47e-52b88d808424"
GPU_NAME = "Tesla V100-PCIE-16GB-LS"
STEPS = 5000
ORDERS = (("stock", "esp"), ("esp", "stock"), ("stock", "esp"))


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


def write_report(path, report):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def gpu_snapshot():
    return call(["nvidia-smi", "--query-gpu=index,name,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw",
                 "--format=csv,noheader,nounits"]).strip()


def assert_target_idle(gpu, timeout=15):
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        rows = list(csv.reader(call([
            "nvidia-smi", "-i", str(gpu), "--query-gpu=index,name,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]).splitlines(), skipinitialspace=True))
        if len(rows) != 1:
            raise RuntimeError("Could not identify target GPU")
        row = rows[0]
        if int(row[0]) != gpu or row[1] != GPU_NAME or row[2] != GPU_UUID:
            raise RuntimeError("Target GPU identity changed: " + ",".join(row))
        apps = call(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
                     "--format=csv,noheader"]).strip()
        target_apps = [line for line in apps.splitlines() if GPU_UUID in line]
        last = ",".join(row)
        if int(row[3]) <= 16 and int(row[4]) == 0 and not target_apps:
            return {"gpu": last, "compute_apps": apps}
        time.sleep(1)
    raise RuntimeError("Target GPU is occupied; refusing to run: " + last)


def resolved_library(links, name):
    match = re.search(r"^\s*" + re.escape(name) + r"\s+=>\s+(\S+)", links, re.M)
    if match:
        return Path(match.group(1)).resolve()
    for line in links.splitlines():
        match = re.match(r"^\s*(/\S+)\s+\(", line)
        if match and Path(match.group(1)).name == name:
            return Path(match.group(1)).resolve()
    return None


def clean_environment(gpu):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("GMX_", "SPIRAL_", "OMP_", "KMP_", "GOMP_")):
            env.pop(key)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE",
               OMP_PROC_BIND="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               GMX_MAXBACKUP="-1")
    return env


def main(args):
    root = args.root.resolve()
    output = args.output.resolve()
    if args.gpu != 0 or args.cpu not in set(range(20, 40)) | set(range(60, 80)):
        raise ValueError("This isolated run is pinned to V100 GPU 0 and its local NUMA CPUs")
    preflight = assert_target_idle(args.gpu)
    output.mkdir(parents=True, exist_ok=False)

    hashes = {}
    for relative, expected in EXPECTED.items():
        actual = sha(root / relative)
        if actual != expected:
            raise ValueError(f"Artifact hash mismatch for {relative}: {actual}")
        hashes[relative] = actual
    if not PLUGIN.is_file() or sha(PLUGIN) != EXPECTED["runtime/lib/libspiralesp.so"]:
        raise ValueError("ESP plugin missing or does not match the staged runtime")
    hashes["external_esp_plugin"] = sha(PLUGIN)

    esp_gmx = root / "runtime/bin/gmx"
    esp_lib = root / "runtime/lib"
    stock_gmx = root / "stock-runtime/bin/gmx"
    stock_lib = root / "stock-runtime/lib"
    stock_top = root / "stock-runtime/share/gromacs/top"
    if not all((stock_gmx.is_file(), (stock_lib / "libgromacs.so.11").is_file(),
                (stock_lib / "libmuparser.so.2").is_file(), stock_top.is_dir(),
                CUDA_LIB.is_dir(), (root / "runtime-deps/libfftw3f.so.3").is_file(),
                (stock_lib / "libfftw3f.so.3").is_file())):
        raise FileNotFoundError("Staged runtimes are incomplete")

    esp_env = clean_environment(args.gpu)
    esp_env.update(LD_LIBRARY_PATH=":".join(map(str, (PLUGIN.parent, esp_lib,
        root / "runtime-deps", CUDA_LIB))), GMXLIB=str(stock_top),
        SPIRAL_GPU_NATIVE="1", SPIRAL_GPU_SHORT_RANGE="1", SPIRAL_GPU_MD_EXPERIMENT="1",
        SPIRAL_GPU_FCRN_EXPERIMENT="1")
    stock_env = clean_environment(args.gpu)
    stock_env.update(LD_LIBRARY_PATH=":".join(map(str, (stock_lib, CUDA_LIB))), GMXLIB=str(stock_top))

    versions = {}
    for name, executable, env, expected_version, lib_dir in (
        ("esp", esp_gmx, esp_env, "2026.0", esp_lib),
        ("stock", stock_gmx, stock_env, "2026.3", stock_lib),
    ):
        version = call([executable, "--version"], env)
        links = call(["ldd", executable], env)
        linked = resolved_library(links, "libgromacs.so.11")
        if f"GROMACS version:     {expected_version}" not in version:
            raise RuntimeError(f"Unexpected {name} version")
        if "not found" in links or linked is None or linked != (lib_dir / "libgromacs.so.11").resolve():
            raise RuntimeError(f"Unexpected {name} library resolution:\n{links}")
        if name == "esp":
            for library in ("libspiralesp.so", "libmuparser.so.2"):
                resolved = resolved_library(links, library)
                if resolved is None or sha(resolved) != EXPECTED[f"runtime/lib/{library}"]:
                    raise RuntimeError(f"Unexpected ESP dependency: {library}")
        (output / f"{name}-version.txt").write_text(version)
        (output / f"{name}-ldd.txt").write_text(links)
        versions[name] = {"version": expected_version, "gmx_sha256": sha(executable),
                          "libgromacs_sha256": sha(linked)}

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "scope": "Three paired, sequential single-GPU runs on GPU0; stock 2026.3 versus ESP 2026.0; accuracy-gated engineering comparison, not algorithm-only attribution",
        "device": {"index": args.gpu, "uuid": GPU_UUID, "name": GPU_NAME, "cpu": args.cpu},
        "configuration": {
            "esp": {"pme_order": 6, "mesh": [72, 72, 72], "rtol": 1e-5,
                    "tpr_sha256": hashes["data/esp-p6-72.tpr"]},
            "stock": {"pme_order": 4, "mesh": [288, 288, 288], "rtol": 1e-6,
                      "tpr_sha256": hashes["data/pme-p4-288.tpr"]},
            "shared_frozen_frame_gate": 1e-4,
        },
        "plan": {"steps_per_run": STEPS, "simulated_ps_per_run": 10,
                 "pairs": len(ORDERS), "pair_order": [list(order) for order in ORDERS],
                 "mpi_ranks": 1, "openmp_threads": 1, "nstlist": 20,
                 "trajectory_output": False},
        "preflight": {"target_gpu": preflight, "all_gpus": gpu_snapshot(),
                      "uptime": call(["uptime"]).strip()},
        "versions": versions,
        "artifact_sha256": hashes,
        "rows": [],
        "limitations": [
            "GPUs 1-3 were occupied by unrelated FLOWR generation; only idle GPU0 was used.",
            "Other GPU jobs share the host CPU, so the benchmark thread was pinned to CPU20 and engine order crossed.",
            "ESP and stock use different GROMACS versions and SIMD builds; report is end-to-end, not pure algorithm attribution.",
            "Three 10 ps pairs are a fast throughput check, not long-trajectory sampling.",
        ],
    }
    write_report(output / "report.json", report)

    def run_one(pair_index, variant, steps, pilot=False):
        idle = assert_target_idle(args.gpu)
        folder = output / (f"pilot-{variant}" if pilot else f"pair-{pair_index + 1}-{variant}")
        folder.mkdir()
        executable = esp_gmx if variant == "esp" else stock_gmx
        env = dict(esp_env if variant == "esp" else stock_env)
        tpr = root / ("data/esp-p6-72.tpr" if variant == "esp" else "data/pme-p4-288.tpr")
        if variant == "esp" and not pilot:
            env["SPIRAL_GPU_BENCHMARK_STEPS"] = str(STEPS)
        command = ["taskset", "-c", str(args.cpu), executable, "mdrun", "-s", tpr,
                   "-deffnm", folder / "run", "-nsteps", str(steps), "-ntmpi", "1",
                   "-ntomp", "1", "-nb", "gpu", "-pme", "gpu", "-bonded", "gpu",
                   "-update", "gpu", "-gpu_id", "0", "-pin", "off", "-notunepme",
                   "-nstlist", "20"]
        if not pilot:
            command += ["-resetstep", "500"]
        started = time.monotonic()
        stdout = call(command, env, timeout=360)
        wall = time.monotonic() - started
        (folder / "mdrun.log").write_text(stdout)
        log_path = folder / "run.log"
        if not log_path.is_file():
            raise RuntimeError("Missing GROMACS run log: " + str(folder))
        log = log_path.read_text()
        if "Finished mdrun" not in log or "LINCS WARNING" in stdout + log:
            raise RuntimeError("Incomplete run or LINCS warning: " + str(folder))
        for marker in ("PME tasks will do all aspects on the GPU",
                       "will update and constrain coordinates on the GPU",
                       "Using 1 OpenMP thread"):
            if marker not in stdout:
                raise RuntimeError("Missing expected execution marker: " + marker)
        perf = re.search(r"Performance:\s+([\d.]+)", stdout)
        timing = re.search(r"Time:\s+([\d.]+)\s+([\d.]+)", stdout)
        if not perf or not timing:
            raise RuntimeError("Missing GROMACS timing: " + str(folder))
        row = {"pair": None if pilot else pair_index + 1, "variant": variant,
               "pilot": pilot, "ns_day": float(perf[1]),
               "gromacs_core_seconds": float(timing[1]),
               "gromacs_wall_seconds": float(timing[2]),
               "process_wall_seconds": wall, "command": list(map(str, command)),
               "gpu_before": idle, "run_log_sha256": sha(log_path),
               "stdout_sha256": sha(folder / "mdrun.log"),
               "final_gro_sha256": sha(folder / "run.gro")}
        if variant == "esp":
            receipt_path = folder / f"native-{steps + 1}.json"
            receipt = json.loads(receipt_path.read_text())
            expected_limit = STEPS if not pilot else 200
            if (receipt.get("order"), receipt.get("mesh"), receipt.get("frame"),
                receipt.get("configured_step_limit")) != (6, [72] * 3, steps + 1, expected_limit):
                raise RuntimeError("ESP execution receipt mismatch: " + str(receipt_path))
            row["native_receipt"] = receipt
            row["native_receipt_sha256"] = sha(receipt_path)
        elif "SPIRAL" in stdout + log:
            raise RuntimeError("ESP code unexpectedly appeared in stock run")
        row["gpu_after"] = gpu_snapshot()
        return row

    try:
        for variant in ("stock", "esp"):
            report["rows"].append(run_one(None, variant, 20, pilot=True))
            write_report(output / "report.json", report)
        for pair_index, order in enumerate(ORDERS):
            for variant in order:
                report["rows"].append(run_one(pair_index, variant, STEPS))
                write_report(output / "report.json", report)
                print(json.dumps({"pair": pair_index + 1, "variant": variant,
                                  "ns_day": report["rows"][-1]["ns_day"]}), flush=True)
        paired = []
        for pair_index in range(len(ORDERS)):
            stock = next(r["ns_day"] for r in report["rows"]
                         if r["pair"] == pair_index + 1 and r["variant"] == "stock")
            esp = next(r["ns_day"] for r in report["rows"]
                       if r["pair"] == pair_index + 1 and r["variant"] == "esp")
            paired.append(esp / stock)
        rates = {variant: [r["ns_day"] for r in report["rows"]
                           if not r["pilot"] and r["variant"] == variant]
                 for variant in ("stock", "esp")}
        report["summary"] = {
            "median_ns_day": {key: statistics.median(values) for key, values in rates.items()},
            "paired_esp_to_stock_ratios": paired,
            "median_paired_ratio": statistics.median(paired),
            "gain_percent": 100 * (statistics.median(paired) - 1),
            "paired_ratio_range": [min(paired), max(paired)],
        }
        report["status"] = "complete"
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        write_report(output / "report.json", report)
        print(json.dumps(report["summary"], indent=2), flush=True)
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        report["failed_utc"] = datetime.now(timezone.utc).isoformat()
        write_report(output / "report.json", report)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", type=int, default=20)
    main(parser.parse_args())
