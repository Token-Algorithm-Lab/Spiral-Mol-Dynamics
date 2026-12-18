"""Qualify guarded periodic indexing on the strongest V100-8 Spiral-MD build."""
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import migrate_spiral_md_v1008 as migration


ROOT = Path('/home/ubuntu/spiral-esp-audit/spiral-md-bounded-wrap-20261015-v1008-b')
SOURCE = Path(__file__).resolve().parent / 'gromacs_bounded_wrap'
BASE = migration.BASE
RELEASE_PLUGIN = migration.RELEASE / 'plugin/libspiralesp-release-rebuild.so'
CLEAN_MUPARSER = Path('/home/ubuntu/spiral-fcrn-profile-20260923/opt/gromacs-2026.3-cuda/lib/libmuparser.so.2.3.4')
EXPECTED_BASE_CORE = 'c69c4742a0fc1cbbe527a9e4175bff364c5904c180edc149a6267fca20fe25b3'
EXPECTED_RELEASE_PLUGIN = 'd35f425643357c504329d243148cf2fb2eb7c7710ccbd1bed1f816aec9b4b5b5'
EXPECTED_RELEASE_HEADER = '4cfbf153749c2ddedf7a239a618a86b818bbb5313c514085e211bac12926abe2'
EXPECTED_CLEAN_MUPARSER = '47a11300857679988067c30347f37eb827d5f36e88444f87f50ad1265c13a6b1'
OLD = '__device__ inline int wrap(int x, int n) { return (x % n + n) % n; }'
NEW = '''__device__ inline int wrap(int x, int n) {
    // Exact one-period reduction in the common stencil range, with full fallback.
    if (x >= -n && x < 2*n) {
        if (x < 0) return x+n;
        return x >= n ? x-n : x;
    }
    return (x % n + n) % n;
}'''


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


def relocate(command):
    cuda = str(migration.CUDA.resolve())
    return [word.replace('/usr/local/cuda-12.3', cuda) for word in command]


def build_candidate():
    if sha(BASE / 'lib/libgromacs.so.11.0.0') != EXPECTED_BASE_CORE:
        raise RuntimeError('Strongest AoS core identity changed')
    if sha(RELEASE_PLUGIN) != EXPECTED_RELEASE_PLUGIN:
        raise RuntimeError('Release plugin identity changed')
    if sha(CLEAN_MUPARSER) != EXPECTED_CLEAN_MUPARSER:
        raise RuntimeError('Clean muparser identity changed')
    release_header = migration.RELEASE / 'plugin/pswf_kernels.cuh'
    if sha(release_header) != EXPECTED_RELEASE_HEADER:
        raise RuntimeError('Release periodic-index source changed')

    plugin_dir = ROOT / 'plugin'
    plugin_dir.mkdir()
    for path in sorted((migration.RELEASE / 'plugin').iterdir()):
        if path.suffix in ('.cu', '.cuh', '.h'):
            shutil.copy2(path, plugin_dir / path.name)
    header = plugin_dir / 'pswf_kernels.cuh'
    original = header.read_text()
    if original.count(OLD) != 1:
        raise RuntimeError('Periodic-index patch anchor changed')
    header.write_text(original.replace(OLD, NEW))
    patch = ''.join(difflib.unified_diff(
        original.splitlines(True), header.read_text().splitlines(True),
        fromfile='a/pswf_kernels.cuh', tofile='b/pswf_kernels.cuh'))
    (ROOT / 'guarded_wrap.patch').write_text(patch)

    cuda_lib = migration.CUDA / 'targets/x86_64-linux/lib'
    plugin = plugin_dir / 'libspiralesp-bounded-wrap.so'
    compile_command = [
        str(migration.CUDA / 'bin/nvcc'), '-std=c++17', '-O2', '-arch=sm_70',
        '-lineinfo', '-shared', '-Xcompiler', '-fPIC',
        '-DSPIRAL_ESP_LIBRARY_ONLY', '-DSPIRAL_ESP_RESIDENT',
        str(plugin_dir / 'reciprocal.cu'), '-L' + str(cuda_lib), '-lcufft',
        '-Xlinker', '-rpath', '-Xlinker', str(cuda_lib), '-o', str(plugin),
    ]
    with (plugin_dir / 'compile.log').open('x') as log:
        subprocess.run(compile_command, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=300)

    test = ROOT / 'wrap_gpu_test'
    test_command = [
        str(migration.CUDA / 'bin/nvcc'), '-std=c++17', '-O2', '-arch=sm_70',
        '-I' + str(plugin_dir), str(SOURCE / 'wrap_gpu_test.cu'), '-o', str(test),
    ]
    with (ROOT / 'test-compile.log').open('x') as log:
        subprocess.run(test_command, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=180)

    metadata = json.loads((BASE / 'build.json').read_text())
    if metadata['candidate_core_sha256'] != EXPECTED_BASE_CORE:
        raise RuntimeError('AoS build receipt disagrees with core')
    for path, digest in metadata['objects_sha256'].items():
        if sha(path) != digest:
            raise RuntimeError(f'AoS link object changed: {path}')
    link = relocate(metadata['link'].copy())
    slots = [i for i, word in enumerate(link) if word == str(RELEASE_PLUGIN)]
    if len(slots) != 1:
        raise RuntimeError('Expected exactly one release plugin link input')
    link[slots[0]] = str(plugin)
    old_rpath = '-Wl,-rpath,' + str(migration.RELEASE / 'plugin')
    if link.count(old_rpath) != 1:
        raise RuntimeError('Release plugin rpath changed')
    link[link.index(old_rpath)] = '-Wl,-rpath,' + str(plugin_dir)
    core = ROOT / 'build/lib/libgromacs.so.11.0.0'
    core.parent.mkdir(parents=True)
    link[link.index('-o') + 1] = str(core)
    cwd = migration.RELEASE / 'build/src/gromacs'
    with (ROOT / 'link.log').open('x') as log:
        subprocess.run(link, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=300)
    (core.parent / 'libgromacs.so.11').symlink_to(core.name)
    (ROOT / 'build/bin').mkdir()
    (ROOT / 'build/bin/gmx').symlink_to(migration.RELEASE / 'build/bin/gmx')
    control = ROOT / 'control'
    (control / 'lib').mkdir(parents=True)
    shutil.copy2(BASE / 'lib/libgromacs.so.11.0.0', control / 'lib/libgromacs.so.11.0.0')
    (control / 'lib/libgromacs.so.11').symlink_to('libgromacs.so.11.0.0')
    (control / 'bin').mkdir()
    (control / 'bin/gmx').symlink_to(migration.RELEASE / 'build/bin/gmx')
    for runtime in (ROOT / 'build', control):
        muparser = runtime / 'lib/libmuparser.so.2.3.4'
        shutil.copy2(CLEAN_MUPARSER, muparser)
        (runtime / 'lib/libmuparser.so.2').symlink_to(muparser.name)
    (ROOT / 'gromacs-source').symlink_to(
        migration.RELEASE / 'gromacs-source', target_is_directory=True)

    linked = {}
    for label, runtime in (('control', control), ('candidate', ROOT / 'build')):
        env = dict(os.environ)
        env['LD_LIBRARY_PATH'] = ':'.join((str(runtime / 'lib'),
                                          str(migration.RELEASE / 'build/lib'), str(cuda_lib)))
        linked[label] = subprocess.check_output(
            ['ldd', str(migration.RELEASE / 'build/bin/gmx')], env=env, text=True)
        wanted = RELEASE_PLUGIN if label == 'control' else plugin
        unwanted = plugin if label == 'control' else RELEASE_PLUGIN
        if linked[label].count(str(wanted)) != 1 or str(unwanted) in linked[label] or 'not found' in linked[label]:
            raise RuntimeError(f'{label} runtime dependency isolation failed\n' + linked[label])
    receipt = {
        'schema': 'spiral.md.bounded-wrap-build/v1',
        'status': 'BUILT',
        'scope': 'release reciprocal plugin with exact guarded wrap only; strongest AoS core relinked',
        'production_modified': False,
        'base_core_sha256': EXPECTED_BASE_CORE,
        'release_plugin_sha256': EXPECTED_RELEASE_PLUGIN,
        'clean_muparser_sha256': EXPECTED_CLEAN_MUPARSER,
        'control_core_sha256': sha(control / 'lib/libgromacs.so.11.0.0'),
        'candidate_plugin_sha256': sha(plugin),
        'candidate_core_sha256': sha(core),
        'candidate_header_sha256': sha(header),
        'source_hashes': {p.name: sha(p) for p in sorted(plugin_dir.iterdir()) if p.is_file()},
        'compile_command': compile_command,
        'test_command': test_command,
        'link_command': link,
        'ldd_spiral_lines': {
            label: [line.strip() for line in output.splitlines() if 'spiralesp' in line]
            for label, output in linked.items()
        },
    }
    write(ROOT / 'build.json', receipt)
    return receipt, test


def prepare(folder, build):
    folder.mkdir(parents=True)
    (folder / 'build').symlink_to(build, target_is_directory=True)
    (folder / 'gromacs-source').symlink_to(
        migration.RELEASE / 'gromacs-source', target_is_directory=True)


def main():
    if ROOT.exists():
        raise RuntimeError(f'Campaign root already exists: {ROOT}')
    ROOT.mkdir()
    build, test = build_candidate()
    mature, raw_write = migration.configure_host()
    host_write = mature.write
    candidate_plugin = ROOT / 'plugin/libspiralesp-bounded-wrap.so'
    script = Path(__file__).resolve()

    def audited_write(path, value):
        if value.get('schema') == 'spiral.stable-eval-run/v1':
            value['inputs'].append({'path': str(script), 'sha256': sha(script)})
            cwd = value.get('cwd', '')
            candidate = '/physical/' in cwd or '/candidate-' in cwd
            if candidate:
                value['inputs'] = [item for item in value['inputs']
                                   if item['path'] != str(RELEASE_PLUGIN)]
                value['inputs'].append({'path': str(candidate_plugin),
                                        'sha256': sha(candidate_plugin)})
            runtime = ROOT / ('build' if candidate else 'control')
            muparser = runtime / 'lib/libmuparser.so.2.3.4'
            value['inputs'].append({'path': str(muparser), 'sha256': sha(muparser)})
            if value['task_id'] == 'hermite-stage':
                value['environment']['SPIRAL_GPU_STAGE_TIMING'] = '1'
                value['environment']['GMX_DISABLE_GPU_TIMING'] = '1'
        return host_write(path, value)

    mature.write = audited_write
    state = {
        'schema': 'spiral.md.bounded-wrap-campaign/v1',
        'status': 'RUNNING',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'host': 'V100-8',
        'gpu': 0,
        'cpu': 0,
        'production_modified': False,
        'build': build,
        'static': [],
        'timing': [],
        'stage': [],
        'generality_certificate': False,
        'performance_claim_authorized': False,
    }
    contract = {
        'scope': 'exact guarded positive-modulo reduction in reciprocal spread/gather only',
        'baseline': 'strongest AoS specialized-inline core with release reciprocal plugin',
        'candidate': 'same core objects relinked to one-function reciprocal plugin candidate',
        'static_targets': mature.TARGETS,
        'independent_seeds': [1, 2, 3],
        'timing_steps': 50000,
        'resetstep': 5000,
        'sequence': ['baseline-a', 'candidate-a', 'candidate-b', 'baseline-b'],
        'unchanged': ['TPR', 'P6 mesh', 'integrator', 'each-step ESP solve',
                      'AoS short-range kernel', 'coefficients', 'floating-point force formula',
                      'clean muparser runtime', 'GPU0', 'CPU0'],
    }
    write(ROOT / 'contract.json', contract)
    raw_write(ROOT / 'campaign-running.json', state)

    try:
        test_spec = {
            'schema': 'spiral.stable-eval-run/v1',
            'task_id': 'bounded-wrap-gpu-equivalence',
            'command': [str(test)],
            'cwd': str(ROOT),
            'lock_path': '/home/ubuntu/spiral-md-targets/.gpu0.lock',
            'stdout_path': str(ROOT / 'index-test.json'),
            'stderr_path': str(ROOT / 'index-test.stderr'),
            'inputs': [{'path': str(p), 'sha256': sha(p)} for p in
                       (test, SOURCE / 'wrap_gpu_test.cu',
                        ROOT / 'plugin/pswf_kernels.cuh', script)],
            'expected_outputs': [str(ROOT / 'index-test.json')],
            'max_load_per_cpu': 0.9,
            'min_available_memory_gib': 8,
            'environment': {'CUDA_VISIBLE_DEVICES': '0'},
        }
        raw_write(ROOT / 'index-test.spec.json', test_spec)
        subprocess.run(['/usr/bin/python3', str(mature.RUNNER), '--spec',
                        str(ROOT / 'index-test.spec.json'), '--receipt',
                        str(ROOT / 'index-test.receipt.json')], check=True, timeout=180)
        state['index_test'] = json.loads((ROOT / 'index-test.json').read_text())
        if state['index_test']['mismatches'] != 0:
            raise RuntimeError('Guarded wrap failed exact GPU equivalence')

        physical = ROOT / 'campaign/physical'
        prepare(physical, ROOT / 'build')
        for target in mature.TARGETS:
            for seed in (1, 2, 3):
                mature.admission()
                row = mature.run_static(physical, target, seed)
                state['static'].append(row)
                raw_write(ROOT / f'static-{target}-seed{seed}.json', row)
        state['generality_certificate'] = all(
            all(row['effective'].values()) for row in state['static'])
        if not state['generality_certificate']:
            raise RuntimeError('Five-target static generality gate failed')

        for arm in contract['sequence']:
            folder = ROOT / 'campaign' / arm
            build_dir = ROOT / 'build' if arm.startswith('candidate') else ROOT / 'control'
            prepare(folder, build_dir)
            mature.admission()
            row = mature.run_timing(folder, 'hermite-run', steps=50000, reset=5000)
            row['arm'] = arm
            state['timing'].append(row)
            raw_write(ROOT / f'{arm}.json', row)
            print('ARM_COMPLETE', arm, row['ns_day'], flush=True)
        baseline = sum(row['ns_day'] for row in state['timing']
                       if row['arm'].startswith('baseline')) / 2
        candidate = sum(row['ns_day'] for row in state['timing']
                        if row['arm'].startswith('candidate')) / 2
        state['rates'] = {'baseline_ns_day': baseline, 'candidate_ns_day': candidate}
        state['candidate_over_baseline'] = candidate / baseline

        for arm, build_dir in (('baseline-stage', ROOT / 'control'),
                               ('candidate-stage', ROOT / 'build')):
            folder = ROOT / 'campaign' / arm
            prepare(folder, build_dir)
            mature.admission()
            row = mature.run_timing(folder, 'hermite-stage', steps=5000, reset=500)
            row['arm'] = arm
            timing = row['native_final'].get('stage_timing')
            if not timing or timing['samples'] != 5001:
                raise RuntimeError(f'Incomplete stage timing: {arm}')
            state['stage'].append(row)
            raw_write(ROOT / f'{arm}.json', row)
        state['stage_ratios'] = {
            key: state['stage'][1]['native_final']['stage_timing'][key]
                 / state['stage'][0]['native_final']['stage_timing'][key]
            for key in ('spread_forward_ms_avg', 'solve_gather_force_ms_avg')
        }
        state['performance_claim_authorized'] = True
        state['status'] = 'BOUNDED_WRAP_QUALIFIED'
        state['completed_utc'] = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        state['status'] = 'FAILED'
        state['error'] = repr(error)
        raise
    finally:
        raw_write(ROOT / 'campaign.json', state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == '__main__':
    main()
