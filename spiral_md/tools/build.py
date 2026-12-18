"""Prepare and build the frozen Spiral-MD accuracy-first CUDA variant on Linux."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ASSET = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "3a14fbb441cf06d7af50e03a6d9eb424915b7aff"


def run(command, **kwargs):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(part) for part in command], check=True, **kwargs)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_asset():
    manifest = json.loads((ASSET / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = ASSET / name
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Asset hash mismatch: {name}")


def prepare(upstream, output):
    commit = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != UPSTREAM_COMMIT:
        raise RuntimeError(f"Expected upstream {UPSTREAM_COMMIT}, got {commit}")
    if output.exists():
        raise FileExistsError(f"Build directory already exists: {output}")
    source = output / "source"
    source.parent.mkdir(parents=True)
    shutil.copytree(upstream, source, ignore=shutil.ignore_patterns(".git"))
    for name in ("esp-cuda-short-range.patch", "esp-cpu-short-energy-precision.patch"):
        options = ["--recount"] if name == "esp-cuda-short-range.patch" else []
        run(["git", "apply", "--check", *options, "--unidiff-zero", ASSET / "patches" / name], cwd=source)
        run(["git", "apply", *options, "--unidiff-zero", ASSET / "patches" / name], cwd=source)
    ewald = source / "src/gromacs/ewald"
    patch = ASSET / "patches/esp-cpu-solver-consistency.patch"
    run(["git", "apply", "--check", "--unidiff-zero", patch], cwd=ewald)
    run(["git", "apply", "--unidiff-zero", patch], cwd=ewald)
    overlay = ASSET / "source/gromacs_overlay"
    for subdir in ("ewald", "nbnxm", "nbnxm/cuda"):
        for path in (overlay / subdir).glob("*"):
            if path.is_file():
                shutil.copy2(path, source / "src/gromacs" / subdir / path.name)
    receipt = {
        "upstream_commit": commit,
        "asset_manifest_sha256": sha256(ASSET / "manifest.json"),
        "source": str(source),
    }
    (output / "prepare-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return source


def build(output, cuda_root, cmake, fftw_include, fftw_library, jobs):
    source = output / "source"
    plugin_dir = output / "plugins"
    plugin_dir.mkdir()
    nvcc = cuda_root / "bin/nvcc"
    for name, relative, defines in (
        ("libspiralesp.so", "esp/reciprocal.cu", ["-DSPIRAL_ESP_LIBRARY_ONLY", "-DSPIRAL_ESP_RESIDENT"]),
        ("libspiralpairlist.so", "pairlist/spiral_pairlist_runtime.cu", []),
    ):
        command = [nvcc, "-std=c++17", "-O2", "-arch=sm_70", "-shared", "-Xcompiler", "-fPIC"]
        command += defines
        command += [ASSET / "source/plugins" / relative]
        if name == "libspiralesp.so":
            command += ["-lcufft"]
        else:
            command += ["-I" + str(ASSET / "source/gromacs_overlay/nbnxm")]
        command += ["-o", plugin_dir / name]
        run(command)
    build_dir = output / "build"
    link_flags = " ".join((
        "-Wl,--no-as-needed", str(plugin_dir / "libspiralesp.so"),
        str(plugin_dir / "libspiralpairlist.so"),
        "-Wl,-rpath," + str(plugin_dir),
        "-Wl,-rpath," + str(cuda_root / "lib64"),
    ))
    run([
        cmake, "-S", source, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release",
        "-DGMX_GPU=CUDA", "-DCUDAToolkit_ROOT=" + str(cuda_root),
        "-DCMAKE_CUDA_COMPILER=" + str(nvcc),
        "-DGMX_CUDA_TARGET_SM=70", "-DGMX_CUDA_TARGET_COMPUTE=70",
        "-DGMX_MPI=OFF", "-DGMX_OPENMP=ON", "-DGMX_SIMD=AVX2_256",
        "-DSPIRAL_SKIP_AUXILIARY_DIRS=ON", "-DBUILD_TESTING=OFF",
        "-DGMX_BUILD_UNITTESTS=OFF", "-DGMX_BUILD_MANUAL=OFF",
        "-DGMX_USE_RDTSCP=ON", "-DGMX_FFT_LIBRARY=fftw3",
        "-DFFTWF_INCLUDE_DIR=" + str(fftw_include),
        "-DFFTWF_LIBRARY=" + str(fftw_library),
        "-DREGRESSIONTEST_DOWNLOAD=OFF",
        "-DCMAKE_SHARED_LINKER_FLAGS=" + link_flags,
    ])
    run([cmake, "--build", build_dir, "--target", "gmx", "-j", str(jobs)])
    core = build_dir / "lib/libgromacs.so.11"
    executable = build_dir / "bin/gmx"
    if not core.is_file() or not executable.is_file():
        raise FileNotFoundError("Expected GROMACS core/executable missing after build")
    receipt = {
        "scope": "fresh rebuild from frozen source; requires separate numerical validation",
        "plugins": {path.name: sha256(path) for path in plugin_dir.iterdir()},
        "gromacs": {core.name: sha256(core), executable.name: sha256(executable)},
        "executable": str(executable),
    }
    (output / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="Clean checkout of pinned GROMACS-ESP")
    parser.add_argument("--output", type=Path, required=True, help="New, isolated output directory")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cuda-root", type=Path, default=Path("/usr/local/cuda-12.3"))
    parser.add_argument("--cmake", type=Path, default=Path("cmake"))
    parser.add_argument("--fftw-include", type=Path)
    parser.add_argument("--fftw-library", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    verify_asset()
    output = args.output.resolve()
    prepare(args.upstream.resolve(), output)
    if not args.prepare_only:
        if not args.fftw_include or not args.fftw_library:
            parser.error("--fftw-include and --fftw-library are required for a full build")
        build(output, args.cuda_root.resolve(), args.cmake,
              args.fftw_include.resolve(), args.fftw_library.resolve(), args.jobs)


if __name__ == "__main__":
    main()
