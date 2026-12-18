"""Build an isolated CUDA-graph spread/FFT ESP plugin on V100-8."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path('/home/ubuntu/spiral-esp-audit')
BASE = ROOT / 'spiral-md-fused-map-20260926'
OUT = ROOT / 'spiral-md-graph-spread-20260926'
CUDA = Path('/home/ubuntu/envs/gromacs-2026-cuda')
OLD_PLUGIN = BASE / 'libspiralesp.so'
EXPECTED_CORE = '96ab543aaa68c308f9cd6ceed8f4704feeb47f47ebd76962764ad22cd1ad1174'
EXPECTED_PLUGIN = 'faaba935eb83b687bafef8d397c9f319e25f5fe94294253bc5181b02c0e4b103'
SOURCES = ('reciprocal.cu', 'resident_solver_impl.cuh', 'resident_adapter.cuh',
           'pswf_kernels.cuh', 'resident_map.h', 'resident_solver.h',
           'host_timing.h', 'lean_host.h')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    plugin = OUT / 'libspiralesp.so'
    core = OUT / 'libgromacs.so.11'
    patcher = OUT / 'tools/usr/bin/patchelf'
    if plugin.exists() or core.exists():
        raise FileExistsError('Isolated graph candidate binaries already exist')
    if sha(BASE / 'libgromacs.so.11') != EXPECTED_CORE or sha(OLD_PLUGIN) != EXPECTED_PLUGIN:
        raise RuntimeError('Validated fused-map core/plugin changed')
    for name in SOURCES:
        if not (OUT / name).is_file():
            raise FileNotFoundError(OUT / name)
    if not patcher.is_file():
        raise FileNotFoundError(patcher)
    shutil.copy2(BASE / 'libmuparser.so.2', OUT / 'libmuparser.so.2')
    command = [CUDA / 'bin/nvcc', '-std=c++17', '-O2', '-arch=sm_70',
               '-shared', '-Xcompiler', '-fPIC', '-DSPIRAL_ESP_LIBRARY_ONLY',
               '-DSPIRAL_ESP_RESIDENT', OUT / 'reciprocal.cu',
               '-L' + str(CUDA / 'lib'), '-lcufft',
               '-Xlinker', '-rpath', '-Xlinker', str(CUDA / 'lib'),
               '-o', plugin]
    subprocess.run([str(item) for item in command], check=True, timeout=300)
    shutil.copy2(BASE / 'libgromacs.so.11', core)
    subprocess.run([str(patcher), '--replace-needed', str(OLD_PLUGIN), str(plugin),
                    str(core)], check=True, timeout=30)
    dynamic = subprocess.check_output(['readelf', '-d', str(core)], text=True)
    if str(plugin) not in dynamic or str(OLD_PLUGIN) in dynamic:
        raise RuntimeError('Core did not select isolated graph plugin')
    env = dict(os.environ, LD_LIBRARY_PATH=f'{OUT}:{CUDA / "lib"}')
    gmx = Path('/home/ubuntu/fcrn-esp-8gpu-20260925/stage/runtime/bin/gmx')
    linked = subprocess.check_output(['ldd', str(gmx)], env=env, text=True)
    if str(core) not in linked or str(plugin) not in linked or 'not found' in linked:
        raise RuntimeError('Runtime did not resolve isolated core and plugin')
    receipt = {
        'scope': 'Opt-in CUDA graph of resident spread/forward FFT; copied validated core',
        'baseline_core_sha256': EXPECTED_CORE,
        'baseline_plugin_sha256': EXPECTED_PLUGIN,
        'source_sha256': {name: sha(OUT / name) for name in SOURCES},
        'patchelf_sha256': sha(patcher),
        'binary_sha256': {name: sha(OUT / name) for name in
                          ('libspiralesp.so', 'libgromacs.so.11', 'libmuparser.so.2')},
        'builder_sha256': sha(Path(__file__)),
        'nvcc_version': subprocess.check_output([str(CUDA / 'bin/nvcc'), '--version'], text=True).strip(),
    }
    (OUT / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
