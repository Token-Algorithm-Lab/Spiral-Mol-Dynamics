"""Transfer a hash-closed MD build and frozen inputs without replacing host files."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile

HOME = Path('/home/ubuntu')
AUDIT = HOME / 'spiral-esp-audit'
RELEASE = AUDIT / 'spiral-md-release-rebuild-20261011-a'
HERMITE = AUDIT / 'spiral-md-short-hermite-20261014'
BASE = AUDIT / 'spiral-md-local-dispatch-20261014-d/build'
MIGRATION = AUDIT / 'spiral-md-v1008-migration-20261014-a'
CUDA = HOME / 'opt/spiral-cuda-12.3'
MATRICES = {
    '3ptb': ('3ptb-static-matrix-p6-0p16-20261003-b', '3ptb-conformations-20261003-b'),
    '1s3v': ('1s3v-static-matrix-p6-0p16-20261003-c', '1s3v-conformations-20261003-a'),
    '1of6': ('1of6-static-matrix-p6-0p16-20261003-b', '1of6-conformations-20261003-a'),
    '1hsg': ('1hsg-static-matrix-p6-0p16-20261003-b', '1hsg-conformations-20261003-a'),
    '9nwy': ('9nwy-static-matrix-p6-0p16-20261003-c', '9nwy-conformations-20261003-a'),
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def package():
    staging = MIGRATION / 'outgoing'
    staging.mkdir(parents=True)
    files = {}

    def add(path, destination=None):
        path = Path(path)
        dest = path if destination is None else Path(destination)
        assert path.exists() or path.is_symlink(), path
        if path.is_symlink():
            files[str(dest.relative_to(HOME))] = path
        elif path.is_dir():
            for child in sorted(path.iterdir()):
                add(child, dest / child.name)
        else:
            files[str(dest.relative_to(HOME))] = path

    for root in (BASE, AUDIT / 'spiral-md-mature-hermite-20261014-a/build',
                 HERMITE / 'engine-b', HERMITE / 'fixtures', RELEASE / 'build',
                 RELEASE / 'gromacs-2026.3', RELEASE / 'gromacs-source', RELEASE / 'plugin',
                 HOME / 'spiral-fcrn-profile-20260923/opt/gromacs-2026.3-cuda',
                 HOME / 'miniconda3/pkgs/fftw-3.3.11-nompi_h3b011a4_100/include',
                 HOME / 'miniconda3/pkgs/fftw-3.3.11-nompi_h3b011a4_100/lib'):
        add(root)
    add(HERMITE / 'error_policy_20261004_v3.json')
    add(AUDIT / 'hardware-single-20260928/stable_eval_runner.py')
    history = AUDIT / 'spiral-md-gmx2026p3-native-dd-20261006-a'
    for name in ('run_gmx2026p3_native_short_static_pair.py', 'score_multiframe_static_matrix.py'):
        add(history / name)
    timing = RELEASE / 'equal-error-abba-five-target-rebuild-b/3ptb'
    for name in ('3ptb-pair-1-stock.spec.json', '3ptb-pair-2-spiral.spec.json'):
        add(timing / name)
        spec = json.loads((timing / name).read_text())
        add(spec['command'][spec['command'].index('-s') + 1])
    for target, (matrix_name, frames_name) in MATRICES.items():
        matrix = HOME / 'spiral-md-targets' / matrix_name
        add(matrix / 'audit-input.json')
        for seed in (1, 2, 3):
            folder = matrix / f'seed{seed}'
            for name in ('charged.tpr', 'spiral_p6_0p16-zeroq.tpr'):
                add(folder / 'spiral_p6_0p16' / name)
            add(HOME / 'spiral-md-targets' / frames_name / f'seed{seed}/nvt.gro')
            for ref in ('stock_double_p10_0p03', 'stock_double_p10_0p04'):
                for arm in ('charged', 'zeroq'):
                    for name in ('forces.xvg', 'energy.xvg', 'gmx_d.debug'):
                        add(folder / ref / arm / name)
        for arm in ('charged', 'zeroq'):
            add(HERMITE / f'engine-pair-b/static/{target}/hermite/{arm}/local-table.f32')
    source_cuda = Path('/usr/local/cuda-12.3')
    for name in ('nvcc', 'nvcc.profile', 'cudafe++', 'ptxas', 'fatbinary', 'nvlink', 'bin2c', 'cuobjdump', 'crt'):
        add(source_cuda / 'bin' / name, CUDA / 'bin' / name)
    for name in ('nvvm', 'include', 'lib64', 'version.json'):
        add(source_cuda / name, CUDA / name)
    add(source_cuda / 'targets/x86_64-linux/include', CUDA / 'targets/x86_64-linux/include')
    lib = source_cuda / 'targets/x86_64-linux/lib'
    for pattern in ('libcufft.so*', 'libcudart.so*', 'libcudart_static.a', 'libcudadevrt.a', 'libculibos.a'):
        for path in lib.glob(pattern):
            add(path, CUDA / 'targets/x86_64-linux/lib' / path.name)
    manifest = {}
    archive = staging / 'payload.tgz'
    with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
        for name, path in sorted(files.items()):
            if path.is_symlink():
                manifest[name] = {'type': 'symlink', 'target': os.readlink(path)}
            else:
                manifest[name] = {'type': 'file', 'sha256': sha(path), 'bytes': path.stat().st_size}
            tar.add(path, arcname=name, recursive=False)
    write(staging / 'manifest.json', manifest)
    write(staging / 'package.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
          'source_host': 'V100-4:50022', 'destination_host': 'V100-8:51122',
          'archive_sha256': sha(archive), 'archive_bytes': archive.stat().st_size,
          'manifest_sha256': sha(staging / 'manifest.json'), 'entries': len(manifest),
          'baseline_core_sha256': sha(BASE / 'lib/libgromacs.so.11.0.0'),
          'cuda_original_root': str(source_cuda), 'cuda_deployed_root': str(CUDA)})
    print('PACKAGE_COMPLETE', archive.stat().st_size, len(manifest), flush=True)


def matches(path, info):
    if info['type'] == 'symlink':
        return path.is_symlink() and os.readlink(path) == info['target']
    return path.is_file() and not path.is_symlink() and sha(path) == info['sha256']


def install():
    incoming = MIGRATION / 'incoming'
    package_info = json.loads((incoming / 'package.json').read_text())
    manifest = json.loads((incoming / 'manifest.json').read_text())
    assert sha(incoming / 'payload.tgz') == package_info['archive_sha256']
    assert sha(incoming / 'manifest.json') == package_info['manifest_sha256']
    existing = 0
    # Preflight all collisions before any deployment; never overwrite different bytes.
    for name, info in manifest.items():
        path = HOME / name
        assert path.is_relative_to(HOME) and '..' not in Path(name).parts
        assert path.parent.resolve().is_relative_to(HOME.resolve()), path
        if path.exists() or path.is_symlink():
            if not matches(path, info):
                raise RuntimeError('Existing host file differs: ' + str(path))
            existing += 1
    with tarfile.open(incoming / 'payload.tgz', 'r:gz') as tar:
        members = tar.getmembers()
        assert len(members) == len(manifest) and {m.name for m in members} == set(manifest)
        for member in members:
            path = HOME / member.name
            if path.exists() or path.is_symlink():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tar.extract(member, path=HOME)
    assert all(matches(HOME / name, info) for name, info in manifest.items())
    write(MIGRATION / 'deployment.json', {**package_info, 'status': 'HASH_VERIFIED_DEPLOYMENT',
          'verified_entries': len(manifest), 'identical_existing_preserved': existing,
          'installed_entries': len(manifest) - existing, 'different_existing_overwritten': 0,
          'destination_hostname': subprocess.check_output(['hostname'], text=True).strip(),
          'completed_utc': datetime.now(timezone.utc).isoformat()})
    print('DEPLOYMENT_COMPLETE', len(manifest), flush=True)


def configure_host():
    source = MIGRATION / 'source'
    import sys
    sys.path.insert(0, str(source))
    import mature_config as mature
    cuda_lib = CUDA / 'targets/x86_64-linux/lib'
    original_write = mature.write
    original_load = mature.load
    original_runtime_check = mature.runtime_check

    def host_load(name, path):
        module = original_load(name, path)
        original_call = module.call

        def host_call(command, cwd, env, log, prompt=None):
            env = {**env, 'LD_LIBRARY_PATH': env.get('LD_LIBRARY_PATH', '') + ':' + str(cuda_lib)}
            return original_call(command, cwd, env, log, prompt)

        module.call = host_call
        return module

    def host_runtime_check(env, expected, output):
        return original_runtime_check({**env, 'LD_LIBRARY_PATH': env['LD_LIBRARY_PATH'] + ':' + str(cuda_lib)},
                                      expected, output)

    def host_write(path, spec):
        if spec.get('schema') == 'spiral.stable-eval-run/v1':
            env = spec['environment']
            env['LD_LIBRARY_PATH'] = env.get('LD_LIBRARY_PATH', '') + ':' + str(cuda_lib)
            if spec['environment'].get('SPIRAL_GPU_SHORT_HERMITE') == '1':
                spec['environment']['SPIRAL_GPU_SHORT_SPECIALIZED'] = '1'
            # GPU0 is on NUMA0; do not inherit CPU20's opposite-socket affinity.
            if spec['command'][0] == 'taskset':
                spec['command'][spec['command'].index('-c') + 1] = '0'
        elif 'unchanged' in spec:
            spec['unchanged'] = ['CPU0' if item == 'CPU20' else item for item in spec['unchanged']]
            spec['hardware'] = 'V100-8 SXM2 GPU0, same-socket CPU0, CUDA 12.3'
        return original_write(path, spec)

    mature.write = host_write
    mature.load = host_load
    mature.runtime_check = host_runtime_check
    os.environ['LD_LIBRARY_PATH'] = str(cuda_lib) + ':' + str(RELEASE / 'build/lib')
    return mature, original_write


def smoke(tag='smoke-b'):
    mature, original_write = configure_host()
    out = MIGRATION / tag
    out.mkdir()
    (out / 'build').symlink_to(BASE, target_is_directory=True)
    (out / 'gromacs-source').symlink_to(RELEASE / 'gromacs-source', target_is_directory=True)
    state = {'status': 'RUNNING', 'host': 'V100-8', 'GPU': 0, 'CPU': 0, 'timing': [],
             'scope': 'migration canary, not an optimization speedup claim'}
    hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used',
                                        '--format=csv'], text=True)
    original_write(out / 'hardware.json', {'gpu_state': hardware,
                   'topology': subprocess.check_output(['nvidia-smi', 'topo', '-m'], text=True)})
    try:
        mature.admission()
        static = mature.run_static(out, '3ptb', 1)
        stderr = Path(static['report_path']).parent / 'charged.stderr'
        assert 'Spiral local specialized kernels:' in stderr.read_text()
        state['static'] = static
        original_write(out / 'result.json', state)
        for name in ('stock-canary', 'hermite-canary'):
            state['timing'].append(mature.run_timing(out, name, steps=10000, reset=1000))
            original_write(out / 'result.json', state)
        stderr = out / 'timing/hermite-canary/mdrun.stderr'
        assert 'Spiral local specialized kernels:' in stderr.read_text()
        state['status'] = 'MIGRATION_CANARY_PASS'
    except Exception as error:
        state['status'] = 'FAILED'
        state['error'] = repr(error)
        raise
    finally:
        original_write(out / 'result.json', state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('package', 'install', 'smoke'))
    parser.add_argument('--smoke-tag', default='smoke-b')
    args = parser.parse_args()
    if args.action == 'smoke':
        smoke(args.smoke_tag)
    else:
        {'package': package, 'install': install}[args.action]()
