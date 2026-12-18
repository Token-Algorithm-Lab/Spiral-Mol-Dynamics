"""Build isolated ESP map-weight fusion on the validated 50k object set."""

import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


AUDIT = Path('/home/ubuntu/spiral-esp-audit')
REALFFT = AUDIT / 'spiral-md-realfft-20260926'
DETAIL = AUDIT / 'spiral-md-detail-stage-20260926'
LONG = AUDIT / 'spiral-md-long50k-20260926'
FULL_LIST = AUDIT / 'spiral-md-full-list-runtime-20260926'
BUILD = AUDIT / 'esp-native-short-20260924/build/src/gromacs'
FUSED = AUDIT / 'spiral-md-fused-map-20260926'
EXPECTED_DETAIL_PLUGIN = '306f09826b1d5eb45ec83ff4f107e67c9e0a364e9ed26c370bbee868b146f52d'
EXPECTED_OBJECTS = 'eab5ba895c9cc0e5f94f1c44295b2c2131ae324b2a70edce34b69b8edf319f03'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    plugin = FUSED / 'libspiralesp.so'
    core = FUSED / 'libgromacs.so.11'
    if plugin.exists() or core.exists():
        raise FileExistsError('Fused-map output already exists')
    if sha(DETAIL / 'libspiralesp.so') != EXPECTED_DETAIL_PLUGIN:
        raise RuntimeError('Diagnostic baseline plugin changed')
    if sha(LONG / 'objects.rsp') != EXPECTED_OBJECTS:
        raise RuntimeError('Validated 50k object response changed')
    for name in ('reciprocal.cu', 'resident_solver_impl.cuh', 'resident_adapter.cuh'):
        if not (FUSED / name).is_file():
            raise FileNotFoundError(FUSED / name)
    for name in ('host_timing.h', 'lean_host.h', 'pswf_kernels.cuh',
                 'resident_map.h', 'resident_solver.h'):
        shutil.copy2(REALFFT / name, FUSED / name)
    shutil.copy2(REALFFT / 'libmuparser.so.2', FUSED / 'libmuparser.so.2')
    command = ['/usr/local/cuda-12.3/bin/nvcc', '-std=c++17', '-O2', '-arch=sm_70',
               '-shared', '-Xcompiler', '-fPIC', '-DSPIRAL_ESP_LIBRARY_ONLY',
               '-DSPIRAL_ESP_RESIDENT', str(FUSED / 'reciprocal.cu'), '-lcufft',
               '-Xlinker', '-rpath', '-Xlinker', '/usr/local/cuda-12.3/lib64',
               '-o', str(plugin)]
    print('Compiling fused map-weights ESP plugin', flush=True)
    subprocess.run(command, check=True, timeout=300)

    command = shlex.split((BUILD / 'CMakeFiles/libgromacs.dir/link.txt').read_text())
    plugin_slots = [i for i, part in enumerate(command) if part.endswith('/libspiralesp.so')]
    response_slots = [i for i, part in enumerate(command) if part.startswith('@')]
    if len(plugin_slots) != 1 or len(response_slots) != 1:
        raise RuntimeError('Unexpected GROMACS link command')
    command[plugin_slots[0]] = str(plugin)
    command[response_slots[0]] = '@' + str(LONG / 'objects.rsp')
    command.insert(response_slots[0], str(FULL_LIST / 'libspiralpairlist.so'))
    command.insert(response_slots[0], '-Wl,-rpath,' + str(FUSED))
    command[command.index('-o') + 1] = str(core)
    print('Linking isolated fused-map 50k core', flush=True)
    subprocess.run(command, cwd=BUILD, check=True, timeout=300)
    receipt = {'scope': 'opt-in fused physical coordinate mapping and ESP weights; unchanged 50k GROMACS objects',
               'baseline_detail_plugin_sha256': EXPECTED_DETAIL_PLUGIN,
               'baseline_objects_sha256': EXPECTED_OBJECTS,
               'sha256': {name: sha(FUSED / name) for name in (
                   'reciprocal.cu', 'resident_solver_impl.cuh', 'resident_adapter.cuh',
                   'libspiralesp.so', 'libgromacs.so.11', 'libmuparser.so.2')},
               'builder_sha256': sha(Path(__file__))}
    (FUSED / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
