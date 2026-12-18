"""Relink the validated FcRn native-ESP objects with one modified pair-list object."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--hostweights", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()

    build = args.build.resolve()
    hostweights = args.hostweights.resolve()
    runtime = args.runtime.resolve()
    gromacs_build = build / "src/gromacs"
    link_script = gromacs_build / "CMakeFiles/libgromacs.dir/link.txt"
    original_objects = hostweights / "objects.rsp"
    pairlist_object = gromacs_build / "CMakeFiles/libgromacs.dir/nbnxm/pairlist.cpp.o"
    plugin = runtime / "libspiralesp.so"
    for path in (link_script, original_objects, pairlist_object, plugin):
        if not path.is_file():
            raise FileNotFoundError(path)

    runtime.mkdir(parents=True, exist_ok=True)
    pairlist_copy = runtime / "pairlist.cpp.o"
    shutil.copy2(pairlist_object, pairlist_copy)
    objects = shlex.split(original_objects.read_text())
    matches = [i for i, path in enumerate(objects) if path.endswith("/nbnxm/pairlist.cpp.o")]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one pair-list object, found {len(matches)}")
    objects[matches[0]] = str(pairlist_copy)
    for name in ("pme.cpp.o", "pme_gpu.cpp.o", "pme_gpu_internal.cpp.o", "pme_spread.cpp.o"):
        if not any(path == str(hostweights / name) for path in objects):
            raise RuntimeError(f"Validated native-ESP object missing: {name}")
    response = runtime / "spiral-md-objects.rsp"
    response.write_text(" ".join(shlex.quote(path) for path in objects) + "\n")

    command = shlex.split(link_script.read_text())
    plugin_matches = [i for i, part in enumerate(command) if part == str(plugin)]
    response_matches = [i for i, part in enumerate(command) if part.startswith("@")]
    if len(plugin_matches) != 1 or len(response_matches) != 1:
        raise RuntimeError("Link command does not target the intended ESP plugin and response file")
    command[response_matches[0]] = "@" + str(response)
    output = runtime / "libgromacs.so.11.0.0"
    command[command.index("-o") + 1] = str(output)
    subprocess.run(command, cwd=gromacs_build, check=True)

    receipt = {
        "scope": "validated native-ESP core plus experimental GPU pair-list object",
        "hostweights_objects_response_sha256": sha256(original_objects),
        "pairlist_object_sha256": sha256(pairlist_copy),
        "spiral_objects_response_sha256": sha256(response),
        "esp_plugin_sha256": sha256(plugin),
        "core_sha256": sha256(output),
    }
    (runtime / "link-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
