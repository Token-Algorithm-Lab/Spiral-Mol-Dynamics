"""Build an isolated FcRn GROMACS core with GPU-built final neighbor lists."""

import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
BASE = AUDIT / "esp-native-short-20260924"
BUILD = BASE / "build/src/gromacs"
HOSTWEIGHTS = AUDIT / "esp-native-resident-p6-hostweights-20260925-v1"
REALFFT = AUDIT / "spiral-md-realfft-20260926"
PAIRLIST = AUDIT / "spiral-md-final-list-20260926"
RUNTIME = AUDIT / "spiral-md-full-list-runtime-20260926"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flags():
    values = {}
    for line in (BUILD / "CMakeFiles/libgromacs.dir/flags.make").read_text().splitlines():
        key, separator, value = line.partition(" = ")
        if separator:
            values[key] = shlex.split(value)
    return values


def main():
    source = RUNTIME / "src"
    library = PAIRLIST / "libspiralpairlist.so"
    plugin = REALFFT / "libspiralesp.so"
    original_objects = HOSTWEIGHTS / "objects.rsp"
    for path in (source / "pairlist.cpp", source / "nbnxm_gpu_data_mgmt.cpp",
                 source / "spiral_pairlist_runtime.h", library, plugin,
                 original_objects, REALFFT / "libmuparser.so.2"):
        if not path.is_file():
            raise FileNotFoundError(path)
    shutil.copy2(library, RUNTIME / "libspiralpairlist.so")
    shutil.copy2(plugin, RUNTIME / "libspiralesp.so")
    config = flags()
    source_include = "-I" + str(BASE / "source/src/gromacs/nbnxm")
    targets = (
        ("pairlist.cpp", "pairlist.cpp.o", "/usr/bin/c++", "CXX"),
        ("nbnxm_gpu_data_mgmt.cpp", "nbnxm_gpu_data_mgmt.cpp.o",
         "/usr/local/cuda-12.3/bin/nvcc", "CUDA"),
    )
    for name, object_name, compiler, language in targets:
        output = RUNTIME / object_name
        command = [compiler]
        if language == "CUDA":
            command += ["-forward-unknown-to-host-compiler", "-ccbin=/usr/bin/c++"]
        command += config[language + "_DEFINES"]
        command += config[language + "_INCLUDES"]
        command += [source_include]
        command += config[language + "_FLAGS"]
        if language == "CUDA":
            command += ["-x", "cu"]
        command += ["-c", str(source / name), "-o", str(output)]
        print("Compiling", name, flush=True)
        subprocess.run(command, cwd=BUILD, check=True, timeout=300)

    objects = shlex.split(original_objects.read_text())
    replaced = {}
    for name, object_name, _, _ in targets:
        matches = [i for i, path in enumerate(objects)
                   if path.endswith("/nbnxm/" + object_name)]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {name} object, found {len(matches)}")
        replaced[name] = objects[matches[0]]
        objects[matches[0]] = str(RUNTIME / object_name)
    response = RUNTIME / "objects.rsp"
    response.write_text(" ".join(shlex.quote(path) for path in objects) + "\n")

    command = shlex.split((BUILD / "CMakeFiles/libgromacs.dir/link.txt").read_text())
    plugin_slots = [i for i, part in enumerate(command) if part.endswith("/libspiralesp.so")]
    response_slots = [i for i, part in enumerate(command) if part.startswith("@")]
    if len(plugin_slots) != 1 or len(response_slots) != 1:
        raise RuntimeError("Unexpected GROMACS link command")
    command[plugin_slots[0]] = str(RUNTIME / "libspiralesp.so")
    command[response_slots[0]] = "@" + str(response)
    command.insert(response_slots[0], str(RUNTIME / "libspiralpairlist.so"))
    command.insert(response_slots[0], "-Wl,-rpath," + str(RUNTIME))
    output = RUNTIME / "libgromacs.so.11"
    command[command.index("-o") + 1] = str(output)
    print("Linking experimental Spiral-MD core", flush=True)
    subprocess.run(command, cwd=BUILD, check=True, timeout=300)
    shutil.copy2(REALFFT / "libmuparser.so.2", RUNTIME / "libmuparser.so.2")
    receipt = {
        "scope": "validated FcRn ESP objects plus two experimental full-list objects",
        "source_objects_response": str(original_objects),
        "replaced_objects": replaced,
        "sha256": {name: sha(path) for name, path in {
            "pairlist.cpp": source / "pairlist.cpp",
            "nbnxm_gpu_data_mgmt.cpp": source / "nbnxm_gpu_data_mgmt.cpp",
            "pairlist.cpp.o": RUNTIME / "pairlist.cpp.o",
            "nbnxm_gpu_data_mgmt.cpp.o": RUNTIME / "nbnxm_gpu_data_mgmt.cpp.o",
            "objects.rsp": response,
            "libspiralpairlist.so": RUNTIME / "libspiralpairlist.so",
            "libspiralesp.so": RUNTIME / "libspiralesp.so",
            "libgromacs.so.11": output,
        }.items()},
    }
    (RUNTIME / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
