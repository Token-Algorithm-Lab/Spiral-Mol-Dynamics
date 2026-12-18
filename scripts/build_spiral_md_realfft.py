"""Build an isolated FcRn native-ESP runtime with opt-in real FFT."""

import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
SOURCE = AUDIT / "esp-native-resident-p6-fastwrap-runtime-20260925-v2"
HOSTWEIGHTS = AUDIT / "esp-native-resident-p6-hostweights-20260925-v1"
BUILD = AUDIT / "esp-native-short-20260924/build/src/gromacs"
RUNTIME = AUDIT / "spiral-md-realfft-20260926"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    RUNTIME.mkdir(exist_ok=True)
    for name in ("reciprocal.cu", "resident_solver_impl.cuh"):
        if not (RUNTIME / name).is_file():
            raise FileNotFoundError(RUNTIME / name)
    for name in ("host_timing.h", "lean_host.h", "pswf_kernels.cuh",
                 "resident_adapter.cuh", "resident_map.h", "resident_solver.h"):
        shutil.copy2(SOURCE / name, RUNTIME / name)
    for name in ("libmuparser.so.2",):
        shutil.copy2((SOURCE / name).resolve(), RUNTIME / name)

    plugin = RUNTIME / "libspiralesp.so"
    subprocess.run([
        "/usr/local/cuda-12.3/bin/nvcc", "-std=c++17", "-O2", "-arch=sm_70",
        "-shared", "-Xcompiler", "-fPIC", "-DSPIRAL_ESP_LIBRARY_ONLY",
        "-DSPIRAL_ESP_RESIDENT", str(RUNTIME / "reciprocal.cu"), "-lcufft",
        "-Xlinker", "-rpath", "-Xlinker", "/usr/local/cuda-12.3/lib64",
        "-o", str(plugin),
    ], check=True, timeout=240)

    objects = HOSTWEIGHTS / "objects.rsp"
    if not objects.is_file():
        raise FileNotFoundError(objects)
    command = shlex.split((BUILD / "CMakeFiles/libgromacs.dir/link.txt").read_text())
    plugin_slots = [i for i, part in enumerate(command) if part.endswith("/libspiralesp.so")]
    response_slots = [i for i, part in enumerate(command) if part.startswith("@")]
    if len(plugin_slots) != 1 or len(response_slots) != 1:
        raise RuntimeError("Unexpected GROMACS link command")
    command[plugin_slots[0]] = str(plugin)
    command[response_slots[0]] = "@" + str(objects)
    command[command.index("-o") + 1] = str(RUNTIME / "libgromacs.so.11")
    subprocess.run(command, cwd=BUILD, check=True, timeout=240)

    receipt = {
        "scope": "validated FcRn hostweights core objects plus opt-in real-FFT ESP plugin",
        "source_runtime": str(SOURCE),
        "hostweights_objects": str(objects),
        "sha256": {name: sha(RUNTIME / name) for name in (
            "reciprocal.cu", "resident_solver_impl.cuh", "libspiralesp.so",
            "libgromacs.so.11", "libmuparser.so.2")},
        "objects_response_sha256": sha(objects),
    }
    (RUNTIME / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
