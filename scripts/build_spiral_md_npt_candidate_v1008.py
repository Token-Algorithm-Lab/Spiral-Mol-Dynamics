#!/usr/bin/env python3
"""Build an isolated Spiral-MD C-rescale native-ESP candidate on V100-8."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
BASE = AUDIT / "spiral-md-release-rebuild-20261011-a"
PAIR = AUDIT / "spiral-md-pairlist-dynamic-sort-release-20261015-v1008-a"
PAIR_BUILD = PAIR / "candidate-build-dynamic-sort-release-a"
ROOT = Path(os.environ.get(
    "SPIRAL_NPT_BUILD_ROOT", AUDIT / "spiral-md-npt-dynamic-box-candidate-20261015-a"))
PATCHED_GATE = AUDIT / "native_resident_gate_npt.h"
PATCHED_CONFIG = Path(os.environ.get(
    "SPIRAL_NATIVE_CONFIG", AUDIT / "native_resident_config_long_500ps.h"))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command: list[str], cwd: Path, log: Path) -> None:
    completed = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
    log.write_text(completed.stdout)
    if completed.returncode:
        raise RuntimeError(f"command failed rc={completed.returncode}: {completed.stdout[-2000:]}")


def main() -> None:
    ROOT.mkdir(exist_ok=False)
    source = ROOT / "source" / "gromacs" / "ewald"
    objects = ROOT / "objects"
    library = ROOT / "build" / "lib"
    plugin_dir = ROOT / "plugin"
    source.mkdir(parents=True)
    objects.mkdir()
    library.mkdir(parents=True)
    plugin_dir.mkdir()
    base_pme = BASE / "gromacs-2026.3/src/gromacs/ewald/pme.cpp"
    candidate_pme = source / "pme.cpp"
    base_pme_gpu = base_pme.parent / "pme_gpu.cpp"
    candidate_pme_gpu = source / "pme_gpu.cpp"
    candidate_gate = source / "native_resident_gate.h"
    candidate_config = source / "native_resident_config.h"
    candidate_hooks = source / "native_resident_hooks.h"
    shutil.copy2(base_pme, candidate_pme)
    shutil.copy2(base_pme_gpu, candidate_pme_gpu)
    shutil.copy2(PATCHED_GATE, candidate_gate)
    shutil.copy2(PATCHED_CONFIG, candidate_config)
    shutil.copy2(base_pme.parent / "native_resident_hooks.h", candidate_hooks)

    build_cwd = BASE / "build/src/gromacs"
    flags_text = (build_cwd / "CMakeFiles/libgromacs.dir/flags.make").read_text()

    def make_variable(name: str) -> list[str]:
        line = next(row for row in flags_text.splitlines() if row.startswith(f"{name} ="))
        return shlex.split(line.split("=", 1)[1].strip())

    def compile_source(source_path: Path) -> Path:
        output = objects / f"{source_path.name}.o"
        compile_command = (["/usr/bin/c++"] + make_variable("CXX_DEFINES")
                           + ["-I" + str(base_pme.parent),
                              "-I/home/ubuntu/opt/spiral-cuda-12.3/targets/x86_64-linux/include"]
                           + make_variable("CXX_INCLUDES") + make_variable("CXX_FLAGS")
                           + ["-o", str(output), "-c", str(source_path)])
        run(compile_command, build_cwd, ROOT / f"{source_path.name}.compile.log")
        return output

    output = compile_source(candidate_pme)
    pme_gpu_output = compile_source(candidate_pme_gpu)

    old_rsp = PAIR_BUILD / "objects.rsp"
    old_pme_object = str(BASE / "build/src/gromacs/CMakeFiles/libgromacs.dir/ewald/pme.cpp.o")
    old_pme_gpu_object = str(BASE / "build/src/gromacs/CMakeFiles/libgromacs.dir/ewald/pme_gpu.cpp.o")
    rsp_text = old_rsp.read_text()
    if rsp_text.count(old_pme_object) != 1 or rsp_text.count(old_pme_gpu_object) != 1:
        raise RuntimeError("base PME object identity not unique in response file")
    new_rsp = ROOT / "objects.rsp"
    new_rsp.write_text(rsp_text.replace(old_pme_object, str(output)).replace(
        old_pme_gpu_object, str(pme_gpu_output)))

    build = json.loads((PAIR_BUILD / "build.json").read_text())
    link_command = list(build["link_command"])
    output_library = library / "libgromacs.so.11.0.0"
    link_command[link_command.index("-o") + 1] = str(output_library)
    for index, token in enumerate(link_command):
        if token.startswith("@") and token.endswith("objects.rsp"):
            link_command[index] = "@" + str(new_rsp)
    link_cwd = BASE / "build/src/gromacs"
    run(link_command, link_cwd, ROOT / "link.log")
    (library / "libgromacs.so.11").symlink_to(output_library.name)
    (library / "libgromacs.so").symlink_to(output_library.name)
    pairlist_plugin = PAIR_BUILD / "plugin/libspiralpairlist-general.so"
    candidate_plugin = plugin_dir / pairlist_plugin.name
    candidate_plugin.symlink_to(pairlist_plugin)
    ldd_env = os.environ.copy()
    ldd_env["LD_LIBRARY_PATH"] = ":".join((
        str(BASE / "build/lib"),
        "/home/ubuntu/miniconda3/pkgs/fftw-3.3.11-nompi_h3b011a4_100/lib",
        ldd_env.get("LD_LIBRARY_PATH", ""),
    ))
    ldd = subprocess.run(["ldd", str(output_library)], env=ldd_env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True).stdout
    if "not found" in ldd:
        raise RuntimeError(f"candidate has unresolved libraries:\n{ldd}")
    (ROOT / "ldd.txt").write_text(ldd)
    receipt = {
        "schema": "spiral.md.npt-dynamic-box-build/v1", "status": "BUILT",
        "created_utc": datetime.now(timezone.utc).isoformat(), "host": "V100-8",
        "scope": "Isolated C-rescale native-ESP candidate with an explicit 250000-step tier",
        "production_modified": False,
        "source": {"pme_cpp_sha256": sha(candidate_pme),
                   "pme_gpu_cpp_sha256": sha(candidate_pme_gpu),
                   "native_resident_gate_sha256": sha(candidate_gate),
                   "native_resident_config_sha256": sha(candidate_config),
                   "native_resident_hooks_sha256": sha(candidate_hooks)},
        "base_pairlist_build_sha256": sha(PAIR_BUILD / "build.json"),
        "candidate_core": str(output_library),
        "candidate_core_sha256": sha(output_library),
        "candidate_pairlist_plugin": str(candidate_plugin),
        "candidate_pairlist_plugin_sha256": sha(candidate_plugin),
        "object_sha256": sha(output),
        "pme_gpu_object_sha256": sha(pme_gpu_output),
    }
    (ROOT / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
