"""Verify that Python-launched GROMACS jobs map to four distinct V100s."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time


GPU_NAME = "Tesla V100-PCIE-16GB-LS"
CPU_FOR_GPU = {0: 20, 1: 22, 2: 24, 3: 26}
CUDA_LIB = "/usr/local/cuda-12.3/targets/x86_64-linux/lib"


def run(command):
    return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT).stdout


def gpu_rows():
    output = run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used",
                  "--format=csv,noheader,nounits"])
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def app_rows():
    output = run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                  "--format=csv,noheader,nounits"]).strip()
    if not output or "No running processes found" in output:
        return []
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def main(args):
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cards = gpu_rows()
    if len(cards) != 4 or any(row[2] != GPU_NAME or int(row[3]) > 16 for row in cards):
        raise RuntimeError("Unexpected or occupied V100 devices: " + repr(cards))
    if app_rows():
        raise RuntimeError("Existing GPU process detected before mapping audit")

    stock = root / "stock-runtime/bin/gmx"
    tpr = root / "data/pme-p4-288.tpr"
    lib = root / "stock-runtime/lib"
    top = root / "stock-runtime/share/gromacs/top"
    jobs = []
    for gpu in range(4):
        folder = output / f"gpu{gpu}"
        folder.mkdir()
        env = dict(os.environ)
        for key in list(env):
            if key.startswith(("GMX_", "OMP_", "KMP_", "GOMP_")):
                env.pop(key)
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1",
                   OMP_DYNAMIC="FALSE", LD_LIBRARY_PATH=f"{lib}:{CUDA_LIB}",
                   GMXLIB=str(top), GMX_MAXBACKUP="-1")
        command = ["taskset", "-c", str(CPU_FOR_GPU[gpu]), str(stock), "mdrun",
                   "-s", str(tpr), "-deffnm", str(folder / "run"),
                   "-nsteps", "3000", "-ntmpi", "1", "-ntomp", "1",
                   "-nb", "gpu", "-pme", "gpu", "-bonded", "gpu", "-update", "gpu",
                   "-gpu_id", "0", "-pin", "off", "-notunepme", "-nstlist", "20"]
        handle = (folder / "mdrun.log").open("w")
        process = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
        jobs.append({"gpu": gpu, "uuid": cards[gpu][1], "pid": process.pid,
                     "command": command, "process": process, "handle": handle})

    mapping = []
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        observed = app_rows()
        mapping = [{"gpu_uuid": row[0], "pid": int(row[1]),
                    "process_name": row[2], "used_memory_mib": row[3]} for row in observed]
        expected = {(job["uuid"], job["pid"]) for job in jobs}
        if expected.issubset({(item["gpu_uuid"], item["pid"]) for item in mapping}):
            break
        time.sleep(0.5)

    status = 0
    for job in jobs:
        try:
            status |= job["process"].wait(timeout=120) != 0
        except subprocess.TimeoutExpired:
            job["process"].terminate()
            status = 1
        finally:
            job["handle"].close()
    expected = {(job["uuid"], job["pid"]) for job in jobs}
    observed = {(item["gpu_uuid"], item["pid"]) for item in mapping}
    report = {
        "host": run(["hostname"]).strip(),
        "cuda_visible_devices_to_uuid": {str(job["gpu"]): job["uuid"] for job in jobs},
        "expected_processes": [{"gpu": job["gpu"], "uuid": job["uuid"], "pid": job["pid"]}
                               for job in jobs],
        "observed_processes": mapping,
        "distinct_physical_gpu_assignment": expected.issubset(observed) and
                                            len({uuid for uuid, _ in observed}) >= 4,
        "runs": [],
    }
    for job in jobs:
        folder = output / f"gpu{job['gpu']}"
        stdout = (folder / "mdrun.log").read_text()
        run_log = (folder / "run.log").read_text()
        report["runs"].append({"gpu": job["gpu"], "finished": "Finished mdrun" in run_log,
                               "performance_line": next((line.strip() for line in stdout.splitlines()
                                                          if "Performance:" in line), None)})
    (output / "mapping-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if status or not report["distinct_physical_gpu_assignment"] or not all(
            item["finished"] for item in report["runs"]):
        raise RuntimeError("GROMACS process-to-GPU mapping audit failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
