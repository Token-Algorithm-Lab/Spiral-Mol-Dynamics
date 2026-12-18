#!/usr/bin/env python3
"""Build the topology-resident dynamic-sort pairlist candidate on V100-8."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
ROOT = AUDIT / "spiral-md-pairlist-topology-cache-20261015-v1008-a"
RELEASE = AUDIT / "spiral-md-release-rebuild-20261011-a"
BASE = AUDIT / "spiral-md-local-dispatch-20261014-d/build"
CUDA = Path("/home/ubuntu/opt/spiral-cuda-12.3")
CM_BUILD = RELEASE / "build/src/gromacs"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def flags() -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    for line in (CM_BUILD / "CMakeFiles/libgromacs.dir/flags.make").read_text().splitlines():
        key, separator, value = line.partition(" = ")
        if separator:
            values[key] = shlex.split(value)
    return values


def run(command: list[str], log: Path, cwd: Path = CM_BUILD) -> None:
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, timeout=600)
    log.write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}")


def main() -> None:
    source = ROOT / "source"
    output = ROOT / "candidate-build-topology-cache-a"
    if output.exists():
        raise RuntimeError(f"candidate build already exists: {output}")
    for path in (
        source / "gromacs/pairlist.cpp",
        source / "gromacs/nbnxm_gpu_data_mgmt.cpp",
        source / "spiral_pairlist_candidate.cu",
        source / "spiral_pairlist_device.cu",
        source / "spiral_pairlist_runtime.cu",
        source / "spiral_pairlist_runtime.h",
        BASE / "objects.rsp",
        BASE / "build.json",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    (output / "objects").mkdir(parents=True)
    (output / "plugin").mkdir()
    (output / "build/lib").mkdir(parents=True)
    (output / "build/bin").mkdir()
    config = flags()
    nvcc = CUDA / "bin/nvcc"
    plugin = output / "plugin/libspiralpairlist-general.so"
    plugin_command = [
        str(nvcc),
        "-std=c++17",
        "-O3",
        "--generate-code=arch=compute_70,code=[compute_70,sm_70]",
        "-shared",
        "-Xcompiler=-fPIC",
        str(source / "spiral_pairlist_runtime.cu"),
        "-o",
        str(plugin),
    ]
    run(plugin_command, output / "plugin-compile.log", source)

    source_includes = [
        "-I" + str(source),
        "-I" + str(BASE / "src"),
        "-I" + str(BASE / "src/gromacs/nbnxm"),
        "-I" + str(RELEASE / "gromacs-source/src/gromacs/nbnxm"),
    ]
    targets = (
        ("pairlist.cpp", "pairlist.cpp.o", "/usr/bin/c++", "CXX"),
        (
            "nbnxm_gpu_data_mgmt.cpp",
            "nbnxm_gpu_data_mgmt.cpp.o",
            str(nvcc),
            "CUDA",
        ),
    )
    compile_commands = {}
    for name, object_name, compiler, language in targets:
        command = [compiler]
        if language == "CUDA":
            command += ["-forward-unknown-to-host-compiler", "-ccbin=/usr/bin/c++"]
        command += config[language + "_DEFINES"]
        command += source_includes
        command += config[language + "_INCLUDES"]
        command += config[language + "_FLAGS"]
        if language == "CUDA":
            command += ["-x", "cu"]
        output_object = output / "objects" / object_name
        command += ["-c", str(source / "gromacs" / name), "-o", str(output_object)]
        run(command, output / f"{name}.compile.log")
        compile_commands[name] = command

    objects = shlex.split((BASE / "objects.rsp").read_text())
    replacements = {}
    for name, object_name, _, _ in targets:
        matches = [
            index
            for index, path in enumerate(objects)
            if path.endswith("/nbnxm/" + object_name)
        ]
        if len(matches) != 1:
            raise RuntimeError(f"expected one {object_name}, found {len(matches)}")
        replacements[name] = objects[matches[0]]
        objects[matches[0]] = str(output / "objects" / object_name)
    response = output / "objects.rsp"
    response.write_text(" ".join(shlex.quote(path) for path in objects) + "\n")

    base_build = json.loads((BASE / "build.json").read_text())
    link = [part.replace("/usr/local/cuda-12.3", str(CUDA)) for part in base_build["link"]]
    response_slots = [index for index, part in enumerate(link) if part.startswith("@")]
    if len(response_slots) != 1:
        raise RuntimeError("unexpected base link command")
    slot = response_slots[0]
    link[slot] = "@" + str(response)
    link[link.index("-o") + 1] = str(output / "build/lib/libgromacs.so.11.0.0")
    link[slot:slot] = [
        "-Wl,--no-as-needed",
        str(plugin),
        "-Wl,-rpath," + str(output / "plugin"),
    ]
    run(link, output / "link.log")

    library = output / "build/lib/libgromacs.so.11.0.0"
    (output / "build/lib/libgromacs.so.11").symlink_to(library.name)
    shutil.copy2(
        Path("/home/ubuntu/spiral-fcrn-profile-20260923/opt/gromacs-2026.3-cuda/lib/libmuparser.so.2.3.4"),
        output / "build/lib/libmuparser.so.2.3.4",
    )
    (output / "build/lib/libmuparser.so.2").symlink_to("libmuparser.so.2.3.4")
    (output / "build/bin/gmx").symlink_to(RELEASE / "build/bin/gmx")

    ldd = subprocess.run(
        ["ldd", str(library)], text=True, capture_output=True, check=True
    ).stdout
    receipt = {
        "schema": "spiral.md.general-gpu-pairlist-build/v1",
        "status": "BUILT",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": "V100-8",
        "scope": "GROMACS 2026.3 dynamic-sort final pairlist with generation-gated topology residency",
        "production_modified": False,
        "base_core_sha256": sha(BASE / "lib/libgromacs.so.11.0.0"),
        "candidate_core_sha256": sha(library),
        "candidate_plugin_sha256": sha(plugin),
        "source_sha256": {
            path.name: sha(path)
            for path in sorted(source.iterdir())
            if path.is_file()
        }
        | {
            "pairlist.cpp": sha(source / "gromacs/pairlist.cpp"),
            "nbnxm_gpu_data_mgmt.cpp": sha(
                source / "gromacs/nbnxm_gpu_data_mgmt.cpp"
            ),
        },
        "replaced_objects": replacements,
        "compile_commands": compile_commands,
        "plugin_compile_command": plugin_command,
        "link_command": link,
        "ldd_spiral_lines": [line.strip() for line in ldd.splitlines() if "spiral" in line],
    }
    (output / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
