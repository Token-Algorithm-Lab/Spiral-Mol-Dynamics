"""Two crossed FcRn full-MD throughput pairs: current ESP versus stock GPU PME."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
ROOT = Path("/home/ubuntu/fcrn-esp-v1004-20260925/stage")
BASE = AUDIT / "esp-native-short-20260924"
BUILD = AUDIT / "esp-native-resident-p6-fastwrap-runtime-20260925-v2"
OUT = AUDIT / "fcrn-fastwrap-vs-stock-20260925"
ESP = BASE / "build/bin/gmx"
STOCK = ROOT / "stock-runtime/bin/gmx"
INPUT = {"esp": ROOT / "data/esp-p6-72.tpr", "stock": ROOT / "data/pme-p4-288.tpr"}
EXPECTED_TPR = {"esp": "8c1cc9f4270f1ffa8214c737339377f9388c566fefd3ca26f056c0e442d84d89",
                "stock": "09e1d7f0a98734fbe5a35462288067ab85844f76a2230122c2d8fa46312e35d4"}
ORDERS = (("stock", "esp"), ("esp", "stock"))
GPU = 0
CPU = 20
STEPS = 5000
REAL_FFT = False
FULL_LIST = False


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command(args, env=None, timeout=30):
    return subprocess.run([str(x) for x in args], env=env, text=True,
                          capture_output=True, timeout=timeout, check=True).stdout


def gpu_idle():
    used = command(["nvidia-smi", "-i", str(GPU), "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits"]).strip()
    apps = command(["nvidia-smi", "-i", str(GPU), "--query-compute-apps=pid",
                    "--format=csv,noheader"]).strip()
    if int(used) > 16 or apps:
        raise RuntimeError(f"GPU {GPU} occupied: {used} MiB, apps={apps}")
    return {"memory_mib": int(used), "compute_apps": apps}


def environment(variant, folder):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("GMX_", "SPIRAL_", "OMP_", "KMP_", "GOMP_", "MKL_")):
            env.pop(key)
    env.update(CUDA_VISIBLE_DEVICES=str(GPU), OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE",
               OMP_PROC_BIND="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               GMX_MAXBACKUP="-1")
    if variant == "esp":
        env.update(LD_LIBRARY_PATH=f"{BUILD}:{BASE / 'build/lib'}",
                   GMXLIB=str(BASE / "source/share/top"), SPIRAL_GPU_NATIVE="1",
                   SPIRAL_GPU_SHORT_RANGE="1", SPIRAL_GPU_MD_EXPERIMENT="1",
                   SPIRAL_GPU_FCRN_EXPERIMENT="1", SPIRAL_GPU_FAST_WRAP="1",
                   SPIRAL_GPU_BENCHMARK_STEPS=str(STEPS), SPIRAL_GPU_NATIVE_DIR=str(folder),
                   SPIRAL_GPU_AUDIT_DIR=str(folder))
        if REAL_FFT:
            env["SPIRAL_GPU_REAL_FFT"] = "1"
        if FULL_LIST:
            env["SPIRAL_MD_GPU_FULL_LIST"] = "1"
    else:
        env.update(LD_LIBRARY_PATH=f"{ROOT / 'stock-runtime/lib'}:/usr/local/cuda-12.3/targets/x86_64-linux/lib",
                   GMXLIB=str(ROOT / "stock-runtime/share/gromacs/top"))
    return env


def save(report):
    path = OUT / "report.json"
    temporary = OUT / "report.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(pair, variant):
    before = gpu_idle()
    folder = OUT / f"pair-{pair}-{variant}"
    folder.mkdir()
    executable = ESP if variant == "esp" else STOCK
    env = environment(variant, folder)
    args = ["taskset", "-c", str(CPU), str(executable), "mdrun", "-s", str(INPUT[variant]),
            "-deffnm", str(folder / "run"), "-nsteps", str(STEPS), "-ntmpi", "1",
            "-ntomp", "1", "-nb", "gpu", "-pme", "gpu", "-bonded", "gpu",
            "-update", "gpu", "-gpu_id", "0", "-pin", "off", "-notunepme",
            "-nstlist", "20", "-resetstep", "500"]
    start = time.monotonic()
    with (folder / "mdrun.stdout.log").open("w") as stream:
        result = subprocess.run(args, env=env, cwd=folder, text=True, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=600)
    wall = time.monotonic() - start
    stdout = (folder / "mdrun.stdout.log").read_text(errors="replace")
    log = (folder / "run.log").read_text(errors="replace") if (folder / "run.log").exists() else ""
    if result.returncode or "Finished mdrun" not in log or "LINCS WARNING" in stdout + log:
        raise RuntimeError(f"{variant} failed: {stdout[-3000:]} {log[-1000:]}")
    match = re.search(r"Performance:\s+([\d.]+)", stdout)
    if not match:
        raise RuntimeError(f"Missing throughput: {folder}")
    if variant == "esp":
        receipt = json.loads((folder / f"native-{STEPS + 1}.json").read_text())
        if (receipt.get("order"), receipt.get("mesh"), receipt.get("frame")) != (6, [72] * 3, STEPS + 1):
            raise RuntimeError(f"ESP receipt mismatch: {folder}")
        if "SPIRAL native fast-wrap enabled" not in stdout:
            raise RuntimeError("Fast-wrap not enabled")
        if ("SPIRAL native real-FFT enabled" in stdout) != REAL_FFT:
            raise RuntimeError("Real-FFT mode mismatch")
        if ("Spiral-MD GPU full list active" in stdout) != FULL_LIST:
            raise RuntimeError("GPU full-list mode mismatch")
    elif "SPIRAL" in stdout + log:
        raise RuntimeError("Stock run unexpectedly loaded ESP")
    return {"pair": pair, "variant": variant, "ns_day": float(match[1]),
            "process_wall_seconds": wall, "gpu_before": before, "command": args,
            "stdout_sha256": sha(folder / "mdrun.stdout.log"),
            "run_log_sha256": sha(folder / "run.log")}


def main(args):
    global BUILD, OUT, REAL_FFT, FULL_LIST
    BUILD = args.build.resolve()
    OUT = args.output.resolve()
    REAL_FFT = args.real_fft
    FULL_LIST = args.full_list
    if OUT.exists():
        raise FileExistsError(OUT)
    for variant, path in INPUT.items():
        if sha(path) != EXPECTED_TPR[variant]:
            raise RuntimeError(f"TPR identity mismatch: {variant}")
    gpu_idle()
    OUT.mkdir()
    versions = {}
    for variant, exe, lib in (("esp", ESP, BUILD), ("stock", STOCK, ROOT / "stock-runtime/lib")):
        env = environment(variant, OUT)
        version = command([exe, "--version"], env)
        links = command(["ldd", exe], env)
        if "not found" in links or str(lib / "libgromacs.so.11") not in links:
            raise RuntimeError(f"Bad {variant} library mapping: {links}")
        (OUT / f"{variant}-version.txt").write_text(version)
        (OUT / f"{variant}-ldd.txt").write_text(links)
        versions[variant] = {"gmx": sha(exe), "libgromacs": sha(lib / "libgromacs.so.11"),
                             "version": version.split("GROMACS version:", 1)[1].splitlines()[0].strip()}
    versions["esp"]["plugin"] = sha(BUILD / "libspiralesp.so")
    if FULL_LIST:
        versions["esp"]["pairlist_plugin"] = sha(BUILD / "libspiralpairlist.so")
    report = {"status": "running", "metric": "FcRn complete MD ns/day, ESP/stock",
              "real_fft": REAL_FFT, "full_list": FULL_LIST,
              "script_sha256": sha(Path(__file__)),
              "device": {"gpu": GPU, "cpu": CPU}, "steps_per_run": STEPS,
              "order": ORDERS, "tpr_sha256": EXPECTED_TPR, "versions": versions,
              "rows": [], "limitations": ["Equal frozen-frame accuracy gate, distinct TPR PME settings.",
                  "ESP GROMACS 2026.0 versus stock 2026.3; deployable-system, not pure-algorithm, comparison."]}
    save(report)
    try:
        for pair, order in enumerate(ORDERS, 1):
            for variant in order:
                row = run(pair, variant)
                report["rows"].append(row)
                save(report)
                print(f"pair={pair} {variant}={row['ns_day']:.3f} ns/day", flush=True)
        ratios = []
        for pair in (1, 2):
            rates = {r["variant"]: r["ns_day"] for r in report["rows"] if r["pair"] == pair}
            ratios.append(rates["esp"] / rates["stock"])
        report["summary"] = {"median_esp_ns_day": statistics.median(r["ns_day"] for r in report["rows"] if r["variant"] == "esp"),
                             "median_stock_ns_day": statistics.median(r["ns_day"] for r in report["rows"] if r["variant"] == "stock"),
                             "paired_ratios": ratios, "median_ratio": statistics.median(ratios),
                             "gain_percent": 100 * (statistics.median(ratios) - 1)}
        report["status"] = "complete"
        save(report)
        print(json.dumps(report["summary"]), flush=True)
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        save(report)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=BUILD)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--real-fft", action="store_true")
    parser.add_argument("--full-list", action="store_true")
    main(parser.parse_args())
