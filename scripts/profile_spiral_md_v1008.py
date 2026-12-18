"""Profile the strongest Spiral-MD AoS build on the V100-8 worker.

This is a diagnostic run, not a throughput benchmark. The two profiles are kept
separate because ESP stage timing synchronizes the PME stream and perturbs overlap.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import migrate_spiral_md_v1008 as migration


ROOT = Path('/home/ubuntu/spiral-esp-audit/spiral-md-aos-profile-20261015-a')
STEPS = 5000
RESET = 500


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    if ROOT.exists():
        raise RuntimeError(f'Profile root already exists: {ROOT}')
    ROOT.mkdir()
    (ROOT / 'build').symlink_to(migration.BASE, target_is_directory=True)
    (ROOT / 'gromacs-source').symlink_to(
        migration.RELEASE / 'gromacs-source', target_is_directory=True)

    mature, raw_write = migration.configure_host()
    host_write = mature.write
    script = Path(__file__).resolve()

    def profile_write(path, value):
        if value.get('schema') == 'spiral.stable-eval-run/v1':
            task = value['task_id']
            env = value['environment']
            env['GMX_DISABLE_GPU_TIMING'] = '1'
            if task == 'hermite-gmx-profile':
                env.pop('GMX_DISABLE_GPU_TIMING')
                env['GMX_ENABLE_GPU_TIMING'] = '1'
            elif task == 'hermite-esp-stage-profile':
                env['SPIRAL_GPU_STAGE_TIMING'] = '1'
            else:
                raise RuntimeError(f'Unexpected profile task: {task}')
            value['inputs'].append({'path': str(script), 'sha256': sha(script)})
        return host_write(path, value)

    mature.write = profile_write
    state = {
        'schema': 'spiral.md.profile/v1',
        'status': 'RUNNING',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'host': 'V100-8',
        'gpu': 0,
        'cpu': 0,
        'steps': STEPS,
        'resetstep': RESET,
        'baseline_core_sha256': sha(migration.BASE / 'lib/libgromacs.so.11.0.0'),
        'scope': 'diagnostic attribution only; instrumented rates are not benchmark claims',
        'profiles': [],
    }
    raw_write(ROOT / 'contract.json', state)

    try:
        for name in ('hermite-gmx-profile', 'hermite-esp-stage-profile'):
            mature.admission()
            result = mature.run_timing(ROOT, name, steps=STEPS, reset=RESET)
            folder = ROOT / 'timing' / name
            result['run_log_sha256'] = sha(folder / 'run.log')
            result['stderr_sha256'] = sha(folder / 'mdrun.stderr')
            if name == 'hermite-esp-stage-profile':
                timing = result['native_final'].get('stage_timing')
                if not timing or timing['samples'] != STEPS + 1:
                    raise RuntimeError('ESP stage timing receipt is incomplete')
            state['profiles'].append(result)
            raw_write(ROOT / f'{name}.json', result)
        state['status'] = 'PROFILE_COMPLETE'
        state['completed_utc'] = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        state['status'] = 'FAILED'
        state['error'] = repr(error)
        raise
    finally:
        raw_write(ROOT / 'result.json', state)

    print(json.dumps(state, indent=2), flush=True)


if __name__ == '__main__':
    main()
