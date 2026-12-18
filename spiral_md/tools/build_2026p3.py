"""Rebuild the benchmarked Spiral-MD 2026.3 source path from a pinned GROMACS tarball."""

import argparse
import hashlib
import json
from pathlib import Path
import posixpath
import shutil
import subprocess
import sys
import tarfile


ASSET = Path(__file__).resolve().parents[1]
UPSTREAM_SHA256 = "1094b7bbc6a3960223827114626657110b40096cdf9598a727935fc84ebf8aa0"
UPSTREAM_ROOT = "gromacs-2026.3"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command, **kwargs):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(value) for value in command], check=True, **kwargs)


def verify_asset():
    checker = ASSET / "tools/check_release.py"
    if not checker.is_file():
        checker = ASSET / "tools/verify_release.py"
    run([sys.executable, checker])


def prepare(upstream_tar, output):
    actual = sha256(upstream_tar)
    if actual != UPSTREAM_SHA256:
        raise RuntimeError(f"Expected upstream SHA-256 {UPSTREAM_SHA256}, got {actual}")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    output.mkdir(parents=True)
    with tarfile.open(upstream_tar, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            name = member.name.rstrip("/")
            if (name != UPSTREAM_ROOT and not name.startswith(UPSTREAM_ROOT + "/")) \
                    or ".." in name.split("/") or member.islnk():
                raise RuntimeError(f"Unexpected upstream archive member: {member.name}")
            if member.issym():
                target = posixpath.normpath(posixpath.join(
                    posixpath.dirname(name), member.linkname
                ))
                if (posixpath.isabs(member.linkname)
                        or not target.startswith(UPSTREAM_ROOT + "/")):
                    raise RuntimeError(f"Escaping upstream symlink: {member.name}")
            elif not member.isfile() and not member.isdir():
                raise RuntimeError(f"Unsupported upstream member: {member.name}")
        archive.extractall(output)
    source = output / UPSTREAM_ROOT
    overlay = ASSET / "source/gromacs2026p3_release"
    for path in sorted(overlay.rglob("*")):
        if path.is_file():
            target = source / path.relative_to(overlay)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    receipt = {
        "upstream_tar_sha256": actual,
        "asset_manifest_sha256": sha256(ASSET / "manifest.json"),
        "overlay_files": sum(path.is_file() for path in overlay.rglob("*")),
    }
    (output / "prepare-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return source


def build(source, output, cuda_root, cmake, fftw_include, fftw_library, jobs):
    nvcc = cuda_root / "bin/nvcc"
    plugin_source = ASSET / "source/gromacs2026p3_release_plugin"
    plugin_output = output / "plugin"
    plugin_output.mkdir()
    plugin = plugin_output / "libspiralesp-release-rebuild.so"
    run([
        nvcc, "-std=c++17", "-O2", "-arch=sm_70", "-shared", "-Xcompiler", "-fPIC",
        "-DSPIRAL_ESP_LIBRARY_ONLY", "-DSPIRAL_ESP_RESIDENT",
        plugin_source / "reciprocal.cu", "-lcufft", "-Xlinker", "-rpath",
        "-Xlinker", cuda_root / "lib64", "-o", plugin,
    ], cwd=plugin_source)
    build_dir = output / "build"
    link_flags = f"-Wl,--no-as-needed {plugin} -Wl,-rpath,{plugin_output}"
    run([
        cmake, "-S", source, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release",
        "-DGMX_GPU=CUDA", "-DCMAKE_CUDA_COMPILER=" + str(nvcc),
        "-DGMX_CUDA_ARCHITECTURES=70", "-DGMX_MPI=OFF", "-DGMX_OPENMP=ON",
        "-DGMX_SIMD=AVX2_256", "-DGMX_FFT_LIBRARY=fftw3",
        "-DFFTWF_INCLUDE_DIR=" + str(fftw_include),
        "-DFFTWF_LIBRARY=" + str(fftw_library),
        "-DBUILD_TESTING=OFF", "-DGMX_BUILD_UNITTESTS=OFF", "-DGMX_BUILD_MANUAL=OFF",
        "-DCMAKE_SHARED_LINKER_FLAGS=" + link_flags,
    ])
    run([cmake, "--build", build_dir, "--target", "gmx", "-j", str(jobs)])
    gmx = build_dir / "bin/gmx"
    core = build_dir / "lib/libgromacs.so.11.0.0"
    if not gmx.is_file() or not core.is_file():
        raise FileNotFoundError("Expected GROMACS executable or shared library missing")
    receipt = {
        "scope": "clean source rebuild; numerical and throughput checks remain separate",
        "gmx_sha256": sha256(gmx),
        "libgromacs_sha256": sha256(core),
        "plugin_sha256": sha256(plugin),
    }
    (output / "build-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-tar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cuda-root", type=Path, default=Path("/usr/local/cuda-12.3"))
    parser.add_argument("--cmake", default="cmake", help="CMake 3.28 or newer")
    parser.add_argument("--fftw-include", type=Path)
    parser.add_argument("--fftw-library", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    verify_asset()
    source = prepare(args.upstream_tar.resolve(), args.output.resolve())
    if not args.prepare_only:
        if not args.fftw_include or not args.fftw_library:
            parser.error("--fftw-include and --fftw-library are required for a full build")
        build(source, args.output.resolve(), args.cuda_root.resolve(), args.cmake,
              args.fftw_include.resolve(), args.fftw_library.resolve(), args.jobs)


if __name__ == "__main__":
    main()
