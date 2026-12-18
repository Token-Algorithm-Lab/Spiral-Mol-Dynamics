"""FcRn same-core ABBA: native versus complete GPU pair-list construction."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from benchmark_spiral_md_v1008 import (
    EXPECTED, RUNTIME_LIBS, SPIRAL_HASHES, SPIRAL_LIB, STOCK_TOP,
    assert_gpus_idle, energy_rows, gpu_snapshot, linked_path, run, sha, write_json,
)


STEPS = 5000
MODES = ('native_list', 'gpu_list', 'gpu_list', 'native_list')


def timing(log, activity):
    match = re.search(r'^\s*' + re.escape(activity) +
                      r'\s+\d+\s+\d+\s+\d+\s+([\d.]+)', log, re.M)
    if not match:
        raise ValueError('Missing timing activity: ' + activity)
    return float(match[1])


def run_one(index, mode, output, gmx, tpr, gpu, cpu, common_env):
    assert_gpus_idle()
    folder = output / f'{index:02d}-{mode}'
    folder.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('GMX_', 'SPIRAL_', 'OMP_', 'KMP_', 'GOMP_', 'MKL_'))}
    env.update(common_env)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
               OMP_DYNAMIC='FALSE', OMP_PROC_BIND='FALSE',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', GMX_MAXBACKUP='-1',
               SPIRAL_GPU_NATIVE='1', SPIRAL_GPU_SHORT_RANGE='1',
               SPIRAL_GPU_FAST_WRAP='1', SPIRAL_GPU_MD_EXPERIMENT='1',
               SPIRAL_GPU_FCRN_EXPERIMENT='1', SPIRAL_GPU_BENCHMARK_STEPS=str(STEPS),
               SPIRAL_GPU_NATIVE_DIR=str(folder), SPIRAL_GPU_AUDIT_DIR=str(folder))
    if mode == 'gpu_list':
        env['SPIRAL_MD_GPU_FULL_LIST'] = '1'
    command = ['taskset', '-c', str(cpu), str(gmx), 'mdrun', '-s', str(tpr),
               '-deffnm', str(folder / 'run'), '-nsteps', str(STEPS),
               '-ntmpi', '1', '-ntomp', '1', '-nb', 'gpu', '-pme', 'gpu',
               '-bonded', 'gpu', '-update', 'gpu', '-gpu_id', '0', '-pin', 'off',
               '-notunepme', '-nstlist', '20', '-resetstep', '500']
    row = {'index': index, 'mode': mode, 'gpu': gpu, 'cpu': cpu,
           'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES'], 'command': command,
           'start_utc': datetime.now(timezone.utc).isoformat(),
           'gpu_before': gpu_snapshot()}
    (folder / 'command.json').write_text(json.dumps(row, indent=2) + '\n')
    started = time.monotonic()
    observed_gpu = None
    with (folder / 'mdrun.log').open('w') as stream:
        process = subprocess.Popen(command, cwd=folder, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        row['pid'] = process.pid
        try:
            next_sample = time.monotonic()
            while process.poll() is None:
                if time.monotonic() - started > 180:
                    raise TimeoutError(f'{mode} exceeded 180 seconds')
                if observed_gpu is None and time.monotonic() >= next_sample:
                    snapshot = gpu_snapshot()
                    uuid_to_gpu = {parts[2].strip(): int(parts[0]) for line in snapshot.splitlines()
                                   if (parts := line.split(','))}
                    apps = run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                '--format=csv,noheader']).strip()
                    for line in apps.splitlines():
                        parts = [part.strip() for part in line.split(',')]
                        if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) == process.pid:
                            observed_gpu = uuid_to_gpu[parts[0]]
                            if observed_gpu != gpu:
                                raise RuntimeError(f'PID {process.pid} used GPU{observed_gpu}, expected GPU{gpu}')
                    next_sample = time.monotonic() + 1
                time.sleep(0.25)
            if observed_gpu is None:
                raise RuntimeError(f'Physical GPU assignment was not observed for PID {process.pid}')
        except BaseException:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
            raise
    if process.returncode != 0:
        raise RuntimeError(f'{mode} exited {process.returncode}: ' +
                           (folder / 'mdrun.log').read_text(errors='replace')[-3000:])
    stdout = (folder / 'mdrun.log').read_text(errors='replace')
    log = (folder / 'run.log').read_text(errors='replace')
    if 'Finished mdrun' not in log or 'LINCS WARNING' in stdout + log:
        raise RuntimeError(f'{mode} incomplete or LINCS warning')
    if ('Spiral-MD GPU full list active' in stdout) != (mode == 'gpu_list'):
        raise RuntimeError(f'Full-list marker mismatch: {mode}')
    if 'SPIRAL native fast-wrap enabled' not in stdout:
        raise RuntimeError('Fast-wrap marker missing')
    receipt = folder / 'native-5001.json'
    data = json.loads(receipt.read_text())
    if (data.get('frame'), data.get('configured_step_limit')) != (5001, STEPS):
        raise RuntimeError(f'Native lifecycle receipt mismatch: {mode}')
    match = re.search(r'Performance:\s+([\d.]+)', log)
    if not match:
        raise RuntimeError('Performance missing')
    energy_path = folder / 'energy.xvg'
    energy_output = run([gmx, 'energy', '-f', folder / 'run.edr',
                         '-o', energy_path, '-dp'], env=env, cwd=folder,
                        stdin='Potential\nTotal-Energy\nTemperature\n\n')
    (folder / 'energy.log').write_text(energy_output)
    energy = energy_rows(energy_path)
    row.update(pid_gpu_observed=observed_gpu, ns_day=float(match[1]),
               process_wall_seconds=time.monotonic() - started,
               neighbor_search_seconds=timing(log, 'Neighbor search'),
               pme_gpu_mesh_seconds=timing(log, 'PME GPU mesh'),
               wait_gpu_state_copy_seconds=timing(log, 'Wait GPU state copy'),
               energy_first_last=[energy[0], energy[-1]],
               energy_sha256=sha(energy_path),
               native_receipt_sha256=sha(receipt),
               final_gro_sha256=sha(folder / 'run.gro'),
               run_log_sha256=sha(folder / 'run.log'),
               stdout_sha256=sha(folder / 'mdrun.log'),
               gpu_after=gpu_snapshot())
    assert_gpus_idle()
    return row


def main(args):
    root = args.root.resolve()
    output = args.output.resolve()
    if args.gpu not in range(8):
        raise ValueError('GPU must be 0-7')
    gmx = root / 'runtime/bin/gmx'
    tpr = root / 'data/esp-p6-72.tpr'
    if sha(gmx) != EXPECTED['runtime/bin/gmx'] or sha(tpr) != EXPECTED['data/esp-p6-72.tpr']:
        raise ValueError('FcRn executable or TPR hash changed')
    for name, expected in SPIRAL_HASHES.items():
        if sha(SPIRAL_LIB / name) != expected:
            raise ValueError('Runtime library changed: ' + name)
    env = {'LD_LIBRARY_PATH': f'{SPIRAL_LIB}:{RUNTIME_LIBS}', 'GMXLIB': str(STOCK_TOP)}
    check_env = {**os.environ, **env, 'CUDA_VISIBLE_DEVICES': str(args.gpu)}
    links = run(['ldd', gmx], env=check_env)
    if 'not found' in links or linked_path(links, 'libgromacs.so.11') != (SPIRAL_LIB / 'libgromacs.so.11').resolve():
        raise RuntimeError('Wrong runtime library resolution')
    assert_gpus_idle()
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'FcRn 5000-step same-core ABBA; only GPU full-list switch differs',
              'host': run(['hostname']).strip(),
              'configuration': {'gpu': args.gpu, 'cpu': args.cpu, 'steps': STEPS,
                                'modes': MODES, 'gmx_sha256': sha(gmx),
                                'tpr_sha256': sha(tpr),
                                'runtime_sha256': {name: sha(SPIRAL_LIB / name)
                                                   for name in SPIRAL_HASHES},
                                'script_sha256': sha(Path(__file__))},
              'preflight_gpu': gpu_snapshot(), 'rows': []}
    write_json(output / 'report.json', report)
    try:
        for index, mode in enumerate(MODES, 1):
            row = run_one(index, mode, output, gmx, tpr, args.gpu, args.cpu, env)
            report['rows'].append(row)
            write_json(output / 'report.json', report)
            print(f'{index} {mode} {row["ns_day"]:.3f} ns/day', flush=True)
        rows = report['rows']
        ratios = [rows[1]['ns_day'] / rows[0]['ns_day'],
                  rows[2]['ns_day'] / rows[3]['ns_day']]
        report['summary'] = {'native_median_ns_day': statistics.median(
                                 row['ns_day'] for row in rows if row['mode'] == 'native_list'),
                             'gpu_list_median_ns_day': statistics.median(
                                 row['ns_day'] for row in rows if row['mode'] == 'gpu_list'),
                             'paired_ratios': ratios,
                             'paired_ratio_median': statistics.median(ratios)}
        if not all(math.isfinite(x) and x > 0 for x in ratios):
            raise RuntimeError('Invalid throughput ratio')
        report['status'] = 'complete'
        report['completed_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'report.json', report)
        print(json.dumps(report['summary']), flush=True)
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = repr(error)
        write_json(output / 'report.json', report)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--cpu', type=int, default=0)
    main(parser.parse_args())
