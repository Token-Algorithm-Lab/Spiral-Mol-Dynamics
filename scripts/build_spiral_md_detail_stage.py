"""Build an opt-in detailed ESP timing plugin and isolated 50k Spiral-MD core."""

import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


AUDIT = Path('/home/ubuntu/spiral-esp-audit')
REALFFT = AUDIT / 'spiral-md-realfft-20260926'
LONG = AUDIT / 'spiral-md-long50k-20260926'
FULL_LIST = AUDIT / 'spiral-md-full-list-runtime-20260926'
BUILD = AUDIT / 'esp-native-short-20260924/build/src/gromacs'
DETAIL = AUDIT / 'spiral-md-detail-stage-20260926'
EXPECTED_PLUGIN = '013fe85aa9ca24941e9a27d6b5f27401647d51f45bd873de6a8a15586717e7a5'
EXPECTED_OBJECTS = 'eab5ba895c9cc0e5f94f1c44295b2c2131ae324b2a70edce34b69b8edf319f03'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    plugin = DETAIL / 'libspiralesp.so'
    core = DETAIL / 'libgromacs.so.11'
    if plugin.exists() or core.exists():
        raise FileExistsError('Detailed timing output already exists')
    if sha(REALFFT / 'libspiralesp.so') != EXPECTED_PLUGIN:
        raise RuntimeError('Validated ESP plugin changed')
    if sha(LONG / 'objects.rsp') != EXPECTED_OBJECTS:
        raise RuntimeError('Validated 50k object response changed')
    for name in ('reciprocal.cu', 'resident_solver_impl.cuh'):
        if not (DETAIL / name).is_file():
            raise FileNotFoundError(DETAIL / name)
    for name in ('host_timing.h', 'lean_host.h', 'pswf_kernels.cuh',
                 'resident_adapter.cuh', 'resident_map.h', 'resident_solver.h'):
        shutil.copy2(REALFFT / name, DETAIL / name)
    shutil.copy2(REALFFT / 'libmuparser.so.2', DETAIL / 'libmuparser.so.2')
    command = ['/usr/local/cuda-12.3/bin/nvcc', '-std=c++17', '-O2', '-arch=sm_70',
               '-shared', '-Xcompiler', '-fPIC', '-DSPIRAL_ESP_LIBRARY_ONLY',
               '-DSPIRAL_ESP_RESIDENT', str(DETAIL / 'reciprocal.cu'), '-lcufft',
               '-Xlinker', '-rpath', '-Xlinker', '/usr/local/cuda-12.3/lib64',
               '-o', str(plugin)]
    print('Compiling detailed ESP timing plugin', flush=True)
    subprocess.run(command, check=True, timeout=300)

    command = shlex.split((BUILD / 'CMakeFiles/libgromacs.dir/link.txt').read_text())
    plugin_slots = [i for i, part in enumerate(command) if part.endswith('/libspiralesp.so')]
    response_slots = [i for i, part in enumerate(command) if part.startswith('@')]
    if len(plugin_slots) != 1 or len(response_slots) != 1:
        raise RuntimeError('Unexpected GROMACS link command')
    command[plugin_slots[0]] = str(plugin)
    command[response_slots[0]] = '@' + str(LONG / 'objects.rsp')
    command.insert(response_slots[0], str(FULL_LIST / 'libspiralpairlist.so'))
    command.insert(response_slots[0], '-Wl,-rpath,' + str(DETAIL))
    command[command.index('-o') + 1] = str(core)
    print('Linking isolated detailed-timing 50k core', flush=True)
    subprocess.run(command, cwd=BUILD, check=True, timeout=300)
    receipt = {'scope': 'diagnostic CUDA events in ESP plugin; GROMACS object set unchanged from 50k core',
               'baseline_plugin_sha256': EXPECTED_PLUGIN,
               'baseline_objects_sha256': EXPECTED_OBJECTS,
               'sha256': {name: sha(DETAIL / name) for name in (
                   'reciprocal.cu', 'resident_solver_impl.cuh', 'libspiralesp.so',
                   'libgromacs.so.11', 'libmuparser.so.2')},
               'builder_sha256': sha(Path(__file__))}
    (DETAIL / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
