"""Crossed four-GPU FcRn throughput comparison of resident ESP and stock PME."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


EXPECTED = {
    "runtime/bin/gmx": "c6b40a14ae990f290a36a046030198681b507c20465d37ce07fee88a9b685e3c",
    "runtime/lib/libgromacs.so.11": "2f7a1ac693b6ec845c1cd3e46163c2ee3741f98ef90e269ae5121eea8e5d478a",
    "runtime/lib/libspiralesp.so": "19d00453539aa76dd73285c20e74f99ff9a66c1ddc96a25fa6ca4d83bebaa012",
    "runtime/lib/libmuparser.so.2": "2ec5423d5ae1ec7ffcabfa6c061ead74e05962687aa5a3e6916ca8a8a780f74d",
    "data/esp-p6-72.tpr": "8c1cc9f4270f1ffa8214c737339377f9388c566fefd3ca26f056c0e442d84d89",
    "data/pme-p4-288.tpr": "09e1d7f0a98734fbe5a35462288067ab85844f76a2230122c2d8fa46312e35d4",
}
PLUGIN = Path("/home/ubuntu/spiral-esp-audit/esp-native-p6-benchmark-20260925/libspiralesp.so")
CUDA_LIB = Path("/usr/local/cuda-12.3/targets/x86_64-linux/lib")
CPU_FOR_GPU = {0: 20, 1: 22, 2: 24, 3: 26}
GPU_NAME = "Tesla V100-PCIE-16GB-LS"
STEPS = 5000


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command, env=None, cwd=None, stdin=None, timeout=60):
    return subprocess.run(
        [str(item) for item in command], env=env, cwd=cwd, input=stdin,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=True, timeout=timeout,
    ).stdout


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def gpu_snapshot():
    return run([
        "nvidia-smi", "--query-gpu=index,name,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]).strip()


def assert_gpus_idle():
    rows = list(csv.reader(gpu_snapshot().splitlines(), skipinitialspace=True))
    if len(rows) != 4 or [int(row[0]) for row in rows] != list(range(4)):
        raise RuntimeError("Expected exactly four visible GPUs")
    for row in rows:
        if row[1] != GPU_NAME or int(row[3]) > 16 or int(row[4]) != 0:
            raise RuntimeError("A GPU is busy or unexpected: " + ",".join(row))
    apps = run([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
        "--format=csv,noheader",
    ]).strip()
    if apps and "No running processes found" not in apps:
        raise RuntimeError("Existing compute process detected: " + apps)


def linked_path(links, library):
    match = re.search(r"^\s*" + re.escape(library) + r"\s+=>\s+(\S+)", links, re.M)
    if match:
        return Path(match.group(1)).resolve()
    for line in links.splitlines():
        absolute = re.match(r"^\s*(/\S+)\s+\(", line)
        if absolute and Path(absolute.group(1)).name == library:
            return Path(absolute.group(1)).resolve()
    return None


def variants_for(round_index):
    esp_even = round_index == 0
    return {gpu: ("esp" if ((gpu % 2 == 0) == esp_even) else "stock") for gpu in range(4)}


def main(args):
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for relative, expected in EXPECTED.items():
        actual = sha(root / relative)
        if actual != expected:
            raise ValueError(f"Artifact hash mismatch for {relative}: {actual}")
        hashes[relative] = actual
    if not PLUGIN.is_file() or sha(PLUGIN) != EXPECTED["runtime/lib/libspiralesp.so"]:
        raise ValueError("The existing ESP plugin is missing or differs from the staged build")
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
        raise FileNotFoundError("Staged stock runtime or a required shared library is incomplete")

    esp_env = {
        "LD_LIBRARY_PATH": ":".join(map(str, (PLUGIN.parent, esp_lib,
                                                   root / "runtime-deps", CUDA_LIB))),
        "GMXLIB": str(stock_top),
    }
    stock_env = {
        "LD_LIBRARY_PATH": ":".join(map(str, (stock_lib, CUDA_LIB))),
        "GMXLIB": str(stock_top),
    }
    for engine, executable, env, expected_gromacs in (
        ("esp", esp_gmx, esp_env, esp_lib / "libgromacs.so.11"),
        ("stock", stock_gmx, stock_env, stock_lib / "libgromacs.so.11"),
    ):
        env["CUDA_VISIBLE_DEVICES"] = "0"
        links = run(["ldd", executable], env=env)
        resolved_gromacs = linked_path(links, "libgromacs.so.11")
        expected_hash = EXPECTED["runtime/lib/libgromacs.so.11"] if engine == "esp" else sha(expected_gromacs)
        if ("not found" in links or resolved_gromacs is None or
                sha(resolved_gromacs) != expected_hash):
            raise RuntimeError(f"Wrong or incomplete {engine} library resolution:\n{links}")
        if engine == "esp":
            for library, expected in (
                ("libspiralesp.so", EXPECTED["runtime/lib/libspiralesp.so"]),
                ("libmuparser.so.2", EXPECTED["runtime/lib/libmuparser.so.2"]),
            ):
                resolved = linked_path(links, library)
                if resolved is None or sha(resolved) != expected:
                    raise RuntimeError(f"Wrong ESP dependency resolution for {library}:\n{links}")
        version = run([executable, "--version"], env=env)
        if "GPU support:         CUDA" not in version:
            raise RuntimeError(engine + " runtime lacks CUDA support")
        (output / f"{engine}-version.txt").write_text(version)
        (output / f"{engine}-ldd.txt").write_text(links)
    if "GROMACS version:     2026.0" not in (output / "esp-version.txt").read_text():
        raise RuntimeError("Unexpected ESP engine version")
    if "GROMACS version:     2026.3" not in (output / "stock-version.txt").read_text():
        raise RuntimeError("Unexpected stock engine version")

    assert_gpus_idle()
    stock_hashes = {
        "gmx": sha(stock_gmx), "libgromacs": sha(stock_lib / "libgromacs.so.11"),
        "libmuparser": sha(stock_lib / "libmuparser.so.2"),
        "fftw3f": sha(stock_lib / "libfftw3f.so.3"),
    }
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "host": run(["hostname"]).strip(),
        "scope": "Four independent single-GPU FcRn trajectories; two per engine concurrently, crossed over on every GPU",
        "plan": {
            "gpu_count": 4, "gpu_name": GPU_NAME, "rounds": 2,
            "replicas_per_engine_per_round": 2, "steps_per_run": STEPS,
            "simulated_ps_per_run": 10, "warmup_reset_step": 500,
            "mpi_ranks": 1, "openmp_threads": 1, "cpu_per_gpu": CPU_FOR_GPU,
            "trajectory_output": False, "mapping": {
                "round0": variants_for(0), "round1": variants_for(1),
            },
        },
        "configuration": {
            "esp": {"version": "2026.0", "pme_order": 6, "mesh": [72, 72, 72],
                    "rtol": 1e-5, "tpr_sha256": hashes["data/esp-p6-72.tpr"]},
            "stock": {"version": "2026.3", "pme_order": 4, "mesh": [288, 288, 288],
                      "rtol": 1e-6, "tpr_sha256": hashes["data/pme-p4-288.tpr"]},
            "frozen_frame_engineering_gate": 1e-4,
        },
        "artifact_sha256": {**hashes, "stock_runtime": stock_hashes},
        "preflight": {"gpu_snapshot": gpu_snapshot(), "uptime": run(["uptime"]).strip()},
        "limitations": [
            "This is four-GPU aggregate throughput on PCIe V100 16GB, not strong scaling of one trajectory.",
            "Each engine has two concurrent replicas per round; each GPU runs both engines across the crossover.",
            "Each trajectory is 10 ps with sparse energy output; this is a throughput comparison, not pocket sampling.",
            "PME and ESP use different meshes and GROMACS versions; both inherited the same 1e-4 frozen-frame engineering gate.",
            "Do not compare the absolute rate directly with the legacy 179.235/175.758 ns/day SXM2 result: GPU, CPU threads, PME settings, and output cadence differ.",
        ],
        "groups": [],
    }
    write_json(output / "report.json", report)

    def execute_group(name, round_index, steps, reset_step=None):
        assert_gpus_idle()
        mapping = variants_for(round_index)
        group_dir = output / name
        group_dir.mkdir()
        before_gpu = gpu_snapshot()
        tasks = []
        for gpu in range(4):
            variant = mapping[gpu]
            folder = group_dir / f"gpu{gpu}-{variant}"
            folder.mkdir()
            env = dict(os.environ)
            for key in list(env):
                if key.startswith(("GMX_", "SPIRAL_", "OMP_", "KMP_", "GOMP_")):
                    env.pop(key)
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1",
                       OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       GMX_MAXBACKUP="-1")
            if variant == "esp":
                env.update(esp_env)
                env.update(SPIRAL_GPU_NATIVE="1", SPIRAL_GPU_SHORT_RANGE="1",
                           SPIRAL_GPU_MD_EXPERIMENT="1", SPIRAL_GPU_FCRN_EXPERIMENT="1",
                           SPIRAL_GPU_NATIVE_DIR=str(folder), SPIRAL_GPU_AUDIT_DIR=str(folder))
                if steps == STEPS:
                    env["SPIRAL_GPU_BENCHMARK_STEPS"] = str(STEPS)
                executable = esp_gmx
                tpr = root / "data/esp-p6-72.tpr"
            else:
                env.update(stock_env)
                executable = stock_gmx
                tpr = root / "data/pme-p4-288.tpr"
            command = [executable, "mdrun", "-s", tpr, "-deffnm", folder / "run",
                       "-nsteps", str(steps), "-ntmpi", "1", "-ntomp", "1",
                       "-nb", "gpu", "-pme", "gpu", "-bonded", "gpu", "-update", "gpu",
                       "-gpu_id", "0", "-pin", "off", "-notunepme", "-nstlist", "20"]
            if reset_step is not None:
                command += ["-resetstep", str(reset_step)]
            command = ["taskset", "-c", str(CPU_FOR_GPU[gpu]), *map(str, command)]
            entry = {"gpu": gpu, "cpu": CPU_FOR_GPU[gpu], "variant": variant,
                     "command": command, "tpr_sha256": sha(tpr),
                     "start_utc": datetime.now(timezone.utc).isoformat()}
            (folder / "command.json").write_text(json.dumps(entry, indent=2) + "\n")
            handle = (folder / "mdrun.log").open("w")
            started = time.monotonic()
            process = subprocess.Popen(command, cwd=folder, env=env, stdout=handle,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            tasks.append((entry, folder, env, executable, process, handle, started))

        deadline = time.monotonic() + (360 if steps == STEPS else 120)
        try:
            while any(task[4].poll() is None for task in tasks):
                if time.monotonic() > deadline:
                    raise TimeoutError(name + " exceeded its wall-time limit")
                time.sleep(0.25)
        except BaseException:
            for task in tasks:
                if task[4].poll() is None:
                    task[4].terminate()
            for task in tasks:
                task[4].wait(timeout=10)
            raise
        finally:
            for task in tasks:
                task[5].close()

        rows = []
        for entry, folder, env, executable, process, handle, started in tasks:
            if process.returncode != 0:
                raise RuntimeError(f"{entry['variant']} GPU{entry['gpu']} failed:\n" +
                                   (folder / "mdrun.log").read_text()[-5000:])
            stdout = (folder / "mdrun.log").read_text()
            log = (folder / "run.log").read_text()
            if "Finished mdrun" not in log or "LINCS WARNING" in stdout + log:
                raise RuntimeError("Incomplete run or LINCS warning: " + str(folder))
            for marker in ("PME tasks will do all aspects on the GPU",
                           "will update and constrain coordinates on the GPU"):
                if marker not in stdout:
                    raise RuntimeError("Missing expected GPU path in " + str(folder))
            if "Using 1 OpenMP thread" not in stdout:
                raise RuntimeError("Unexpected OpenMP thread count in " + str(folder))
            perf = re.search(r"Performance:\s+([\d.]+)", stdout)
            timing = re.search(r"Time:\s+([\d.]+)\s+([\d.]+)", stdout)
            if not perf or not timing:
                raise RuntimeError("Missing GROMACS timing in " + str(folder))
            row = dict(entry)
            row.update(ns_day=float(perf[1]), gromacs_core_seconds=float(timing[1]),
                       gromacs_wall_seconds=float(timing[2]),
                       process_wall_seconds=time.monotonic() - started,
                       run_log_sha256=sha(folder / "run.log"),
                       stdout_sha256=sha(folder / "mdrun.log"),
                       final_gro_sha256=sha(folder / "run.gro"))
            if entry["variant"] == "esp":
                receipt_path = folder / f"native-{steps + 1}.json"
                receipt = json.loads(receipt_path.read_text())
                if (receipt.get("order"), receipt.get("mesh"), receipt.get("frame")) != (6, [72] * 3, steps + 1):
                    raise RuntimeError("ESP receipt mismatch: " + str(receipt_path))
                if receipt.get("configured_step_limit") != (STEPS if steps == STEPS else 200):
                    raise RuntimeError("ESP step guard receipt mismatch")
                row.update(native_receipt=receipt, native_receipt_sha256=sha(receipt_path))
            elif "SPIRAL native" in stdout + log:
                raise RuntimeError("ESP code unexpectedly appeared in stock run")
            rows.append(row)

        group = {"name": name, "round_index": round_index,
                 "mapping": {str(k): v for k, v in mapping.items()},
                 "started_utc": min(row["start_utc"] for row in rows),
                 "gpu_before": before_gpu, "gpu_after": gpu_snapshot(), "rows": rows}
        report["groups"].append(group)
        report["status"] = "running"
        write_json(output / "report.json", report)

    try:
        execute_group("pilot-20", 0, 20)
        if args.smoke_only:
            report["status"] = "smoke_complete"
            report["completed_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(output / "report.json", report)
            print(json.dumps({"status": report["status"], "pilot_runs":
                              report["groups"][0]["rows"]}, indent=2, allow_nan=False))
            return
        execute_group("block-1", 0, STEPS, 500)
        execute_group("block-2", 1, STEPS, 500)
        per_gpu = {}
        for gpu in range(4):
            samples = [row for group in report["groups"] if group["name"].startswith("block-")
                       for row in group["rows"] if row["gpu"] == gpu]
            rates = {row["variant"]: row["ns_day"] for row in samples}
            per_gpu[str(gpu)] = {"stock_ns_day": rates["stock"], "esp_ns_day": rates["esp"],
                                 "esp_to_stock_ratio": rates["esp"] / rates["stock"]}
        totals = {}
        for group in report["groups"]:
            if group["name"].startswith("block-"):
                totals[group["name"]] = {
                    variant: sum(row["ns_day"] for row in group["rows"] if row["variant"] == variant)
                    for variant in ("stock", "esp")
                }
        stock_rates = [item["stock_ns_day"] for item in per_gpu.values()]
        esp_rates = [item["esp_ns_day"] for item in per_gpu.values()]
        stock_median = statistics.median(stock_rates)
        esp_median = statistics.median(esp_rates)
        report["summary"] = {
            "stock_per_gpu_median_ns_day": stock_median,
            "esp_per_gpu_median_ns_day": esp_median,
            "stock_per_gpu_range_ns_day": [min(stock_rates), max(stock_rates)],
            "esp_per_gpu_range_ns_day": [min(esp_rates), max(esp_rates)],
            "per_gpu_median_paired_ratio": statistics.median(
                item["esp_to_stock_ratio"] for item in per_gpu.values()),
            "ratio_of_medians": esp_median / stock_median,
            "gain_percent_per_gpu": 100 * (esp_median / stock_median - 1),
            "two_gpu_concurrent_aggregate_ns_day_by_block": totals,
            "mean_two_gpu_concurrent_aggregate_ns_day": {
                variant: statistics.mean(block[variant] for block in totals.values())
                for variant in ("stock", "esp")
            },
            "per_gpu_pairs": per_gpu,
        }
        report["status"] = "complete"
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "report.json", report)
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        report["failed_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "report.json", report)
        raise
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    main(parser.parse_args())
