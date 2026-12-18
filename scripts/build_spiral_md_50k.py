"""Relink an isolated Spiral-MD core with a 50k-step native ESP guard."""

import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess


AUDIT = Path('/home/ubuntu/spiral-esp-audit')
BASE = AUDIT / 'esp-native-short-20260924'
BUILD = BASE / 'build/src/gromacs'
HOSTWEIGHTS = AUDIT / 'esp-native-resident-p6-hostweights-20260925-v1'
FULL_LIST = AUDIT / 'spiral-md-full-list-runtime-20260926'
LONG = AUDIT / 'spiral-md-long50k-20260926'
INPUT = LONG / 'input'
SOURCE = LONG / 'src'
EXPECTED_CORE = '60488762d4acf24311bfeb565de9ad1d8bf8729e313143038c043951a6d323fa'
EXPECTED_OBJECTS = '8070ce05b5cf9617dfdfd033fae1c0ba3cfe8ef0916338827d291a0127000cf8'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def flags():
    values = {}
    for line in (BUILD / 'CMakeFiles/libgromacs.dir/flags.make').read_text().splitlines():
        key, separator, value = line.partition(' = ')
        if separator:
            values[key] = shlex.split(value)
    return values


def main():
    output = LONG / 'libgromacs.so.11'
    if output.exists() or SOURCE.exists():
        raise FileExistsError('Use a fresh isolated long-run build directory')
    if sha(FULL_LIST / 'libgromacs.so.11') != EXPECTED_CORE:
        raise RuntimeError('Validated 5000-step core has changed')
    response = FULL_LIST / 'objects.rsp'
    if sha(response) != EXPECTED_OBJECTS:
        raise RuntimeError('Validated object response has changed')
    for name in ('native_resident_config.h', 'test_native_resident_config.cpp'):
        if not (INPUT / name).is_file():
            raise FileNotFoundError(INPUT / name)
    SOURCE.mkdir(parents=True)
    for pattern in ('*.h', '*.cuh'):
        for path in HOSTWEIGHTS.glob(pattern):
            shutil.copy2(path, SOURCE / path.name)
    for name in ('pme.cpp', 'pme_gpu.cpp'):
        shutil.copy2(HOSTWEIGHTS / name, SOURCE / name)
    shutil.copy2(INPUT / 'native_resident_config.h', SOURCE / 'native_resident_config.h')
    source_text = (SOURCE / 'native_resident_config.h').read_text()
    if ('"50000"' not in source_text or 'return 50000;' not in source_text):
        raise RuntimeError('50k-step guard was not installed')
    subprocess.run(['/usr/bin/c++', '-std=c++17', '-I' + str(SOURCE),
                    str(INPUT / 'test_native_resident_config.cpp'),
                    '-o', str(LONG / 'test_native_resident_config')], check=True, timeout=120)
    subprocess.run([str(LONG / 'test_native_resident_config')], check=True, timeout=30)

    config = flags()
    ewald = BASE / 'source/src/gromacs/ewald'
    for name in ('pme.cpp', 'pme_gpu.cpp'):
        object_path = LONG / (name + '.o')
        command = ['/usr/bin/c++', *config['CXX_DEFINES'], *config['CXX_INCLUDES'],
                   *config['CXX_FLAGS'], '-I/usr/local/cuda-12.3/include',
                   '-I' + str(SOURCE), '-I' + str(ewald), '-c', str(SOURCE / name),
                   '-o', str(object_path)]
        print('Compiling ' + name, flush=True)
        subprocess.run(command, cwd=BUILD, check=True, timeout=300)

    objects = shlex.split(response.read_text())
    for name in ('pme.cpp', 'pme_gpu.cpp'):
        matches = [i for i, path in enumerate(objects) if path.endswith('/' + name + '.o')]
        if len(matches) != 1:
            raise RuntimeError(f'Expected one {name} object, found {len(matches)}')
        objects[matches[0]] = str(LONG / (name + '.o'))
    long_response = LONG / 'objects.rsp'
    long_response.write_text(' '.join(shlex.quote(path) for path in objects) + '\n')

    command = shlex.split((BUILD / 'CMakeFiles/libgromacs.dir/link.txt').read_text())
    plugin_slots = [i for i, part in enumerate(command) if part.endswith('/libspiralesp.so')]
    response_slots = [i for i, part in enumerate(command) if part.startswith('@')]
    if len(plugin_slots) != 1 or len(response_slots) != 1:
        raise RuntimeError('Unexpected GROMACS link command')
    command[plugin_slots[0]] = str(FULL_LIST / 'libspiralesp.so')
    command[response_slots[0]] = '@' + str(long_response)
    command.insert(response_slots[0], str(FULL_LIST / 'libspiralpairlist.so'))
    command.insert(response_slots[0], '-Wl,-rpath,' + str(FULL_LIST))
    command[command.index('-o') + 1] = str(output)
    print('Linking isolated 50k-step Spiral-MD core', flush=True)
    subprocess.run(command, cwd=BUILD, check=True, timeout=300)
    receipt = {'scope': '50k native ESP step guard; only pme.cpp and pme_gpu.cpp rebuilt',
               'baseline_core_sha256': EXPECTED_CORE,
               'sha256': {str(path): sha(path) for path in (
                   INPUT / 'native_resident_config.h', SOURCE / 'pme.cpp',
                   SOURCE / 'pme_gpu.cpp', LONG / 'pme.cpp.o', LONG / 'pme_gpu.cpp.o',
                   long_response, output, Path(__file__))}}
    (LONG / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
