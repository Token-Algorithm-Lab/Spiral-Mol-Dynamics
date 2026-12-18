"""Same-core FcRn opt-in ESP candidate smoke and bounded throughput A/B."""

import argparse
import csv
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
    EXPECTED, RUNTIME_LIBS, STOCK_TOP, assert_gpus_idle, gpu_snapshot,
    linked_path, run, sha, write_json,
)


FUSED = Path('/home/ubuntu/spiral-esp-audit/spiral-md-fused-map-20260926')
HASHES = {
    'libgromacs.so.11': '96ab543aaa68c308f9cd6ceed8f4704feeb47f47ebd76962764ad22cd1ad1174',
    'libspiralesp.so': 'faaba935eb83b687bafef8d397c9f319e25f5fe94294253bc5181b02c0e4b103',
    'libmuparser.so.2': '2ec5423d5ae1ec7ffcabfa6c061ead74e05962687aa5a3e6916ca8a8a780f74d',
}
GRAPH = Path('/home/ubuntu/spiral-esp-audit/spiral-md-graph-spread-20260926')
GRAPH_HASHES = {
    'libgromacs.so.11': '5b1a5a2ec9aa2a302282dbe6d424683bcbaaa4eb13b6e949334d07ad59912cf4',
    'libspiralesp.so': '53e68a8fad85b6d7a547894313a5594561375fe057f258523e8f9af51163f645',
    'libmuparser.so.2': '2ec5423d5ae1ec7ffcabfa6c061ead74e05962687aa5a3e6916ca8a8a780f74d',
}


def energy_rows(path):
    text = path.read_text()
    names = dict(re.findall(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', text))
    if names != {'0': 'Potential', '1': 'Total Energy', '2': 'Temperature'}:
        raise ValueError('Unexpected energy columns: ' + str(names))
    rows = [[float(value) for value in line.split()] for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith(('#', '@'))]
    if not rows or any(len(row) != 4 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError('Invalid energy rows')
    return rows


def coordinates(path):
    lines = path.read_text().splitlines()
    count = int(lines[1])
    values = [tuple(float(line[column:column + 8]) for column in (20, 28, 36))
              for line in lines[2:count + 2]]
    if len(values) != count or not all(math.isfinite(x) for xyz in values for x in xyz):
        raise ValueError('Invalid final coordinates')
    return values


def gpu_for_pid(pid, snapshot):
    uuid_to_gpu = {row[2]: int(row[0]) for row in
                   csv.reader(snapshot.splitlines(), skipinitialspace=True)}
    apps = run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                '--format=csv,noheader']).strip()
    for row in csv.reader(apps.splitlines(), skipinitialspace=True):
        if len(row) >= 2 and row[1].isdigit() and int(row[1]) == pid:
            return uuid_to_gpu[row[0]]
    return None


def one(mode, index, steps, output, gmx, tpr, gpu, cpu, candidate_flag):
    assert_gpus_idle()
    folder = output / f'{index:02d}-{mode}'
    folder.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('GMX_', 'SPIRAL_', 'OMP_', 'KMP_', 'GOMP_', 'MKL_'))}
    env.update(LD_LIBRARY_PATH=f'{FUSED}:{RUNTIME_LIBS}', GMXLIB=str(STOCK_TOP),
               CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
               OMP_DYNAMIC='FALSE', OMP_PROC_BIND='FALSE',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', GMX_MAXBACKUP='-1',
               SPIRAL_GPU_NATIVE='1', SPIRAL_GPU_SHORT_RANGE='1',
               SPIRAL_GPU_FAST_WRAP='1', SPIRAL_MD_GPU_FULL_LIST='1',
               SPIRAL_GPU_MD_EXPERIMENT='1', SPIRAL_GPU_FCRN_EXPERIMENT='1',
               SPIRAL_GPU_NATIVE_DIR=str(folder), SPIRAL_GPU_AUDIT_DIR=str(folder))
    if steps == 5000:
        env['SPIRAL_GPU_BENCHMARK_STEPS'] = str(steps)
    if mode != 'off':
        env[candidate_flag] = '1'
    command = ['taskset', '-c', str(cpu), str(gmx), 'mdrun', '-s', str(tpr),
               '-deffnm', str(folder / 'run'), '-nsteps', str(steps),
               '-ntmpi', '1', '-ntomp', '1', '-nb', 'gpu', '-pme', 'gpu',
               '-bonded', 'gpu', '-update', 'gpu', '-gpu_id', '0', '-pin', 'off',
               '-notunepme', '-nstlist', '20', '-resetstep', str(min(500, steps))]
    row = {'mode': mode, 'command': command, 'gpu': gpu, 'cpu': cpu,
           'environment': {key: value for key, value in env.items()
                           if key.startswith(('SPIRAL_', 'CUDA_', 'OMP_')) or key in ('LD_LIBRARY_PATH', 'GMXLIB')},
           'start_utc': datetime.now(timezone.utc).isoformat(), 'gpu_before': gpu_snapshot()}
    (folder / 'command.json').write_text(json.dumps(row, indent=2) + '\n')
    started = time.monotonic()
    observed = None
    with (folder / 'mdrun.log').open('w') as stream:
        process = subprocess.Popen(command, env=env, cwd=folder, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        row['pid'] = process.pid
        try:
            while process.poll() is None:
                if time.monotonic() - started > (240 if steps == 5000 else 90):
                    raise TimeoutError('Bounded FcRn run exceeded limit')
                if observed is None:
                    observed = gpu_for_pid(process.pid, gpu_snapshot())
                    if observed is not None and observed != gpu:
                        raise RuntimeError(f'PID {process.pid} used GPU{observed}, expected GPU{gpu}')
                time.sleep(0.2)
        except BaseException:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
            raise
    if process.returncode:
        raise RuntimeError((folder / 'mdrun.log').read_text(errors='replace')[-4000:])
    stdout = (folder / 'mdrun.log').read_text(errors='replace')
    log = (folder / 'run.log').read_text(errors='replace')
    if 'Finished mdrun' not in log or 'LINCS WARNING' in stdout + log:
        raise RuntimeError('Incomplete MD or LINCS warning')
    for marker in ('Spiral-MD GPU full list active', 'SPIRAL native fast-wrap enabled',
                   'PME tasks will do all aspects on the GPU'):
        if marker not in stdout:
            raise RuntimeError('Missing runtime marker: ' + marker)
    if mode == 'graph':
        if ('SPIRAL resident spread/FFT CUDA graph captured' not in stdout or
                f'SPIRAL resident spread/FFT graph launches={steps + 1}' not in stdout):
            raise RuntimeError('Graph capture or launch-count marker missing')
    elif 'SPIRAL resident spread/FFT CUDA graph captured' in stdout:
        raise RuntimeError('Graph unexpectedly active in non-graph mode')
    receipt = folder / f'native-{steps + 1}.json'
    native = json.loads(receipt.read_text())
    if (native.get('frame'), native.get('configured_step_limit'), native.get('order'),
            native.get('mesh')) != (steps + 1, steps, 6, [72, 72, 72]):
        raise RuntimeError('Native ESP receipt mismatch')
    energy_path = folder / 'energy.xvg'
    (folder / 'energy.log').write_text(run([gmx, 'energy', '-f', folder / 'run.edr',
                                            '-o', energy_path, '-dp'], env=env, cwd=folder,
                                           stdin='Potential\nTotal-Energy\nTemperature\n\n'))
    match = re.search(r'Performance:\s+([\d.]+)', log)
    if not match:
        raise RuntimeError('Missing GROMACS performance')
    row.update(ns_day=float(match[1]), wall_seconds=time.monotonic() - started,
               observed_gpu=observed, energy_rows=energy_rows(energy_path),
               energy_sha256=sha(energy_path), final_gro_sha256=sha(folder / 'run.gro'),
               receipt_sha256=sha(receipt), stdout_sha256=sha(folder / 'mdrun.log'),
               log_sha256=sha(folder / 'run.log'), gpu_after=gpu_snapshot())
    if steps == 5000 and observed is None:
        raise RuntimeError('Physical GPU assignment not observed')
    assert_gpus_idle()
    return row


def compare(a, b, path_a, path_b):
    left, right = a['energy_rows'], b['energy_rows']
    if len(left) != len(right) or any(x[0] != y[0] for x, y in zip(left, right)):
        raise RuntimeError('Energy sampling times differ')
    energy = {name: max(abs(x[column] - y[column]) for x, y in zip(left, right))
              for column, name in ((1, 'potential_kj_mol'), (2, 'total_kj_mol'),
                                   (3, 'temperature_k'))}
    xyz_a, xyz_b = coordinates(path_a), coordinates(path_b)
    if len(xyz_a) != len(xyz_b):
        raise RuntimeError('Atom count differs')
    energy['max_coordinate_delta_nm'] = max(abs(x - y) for p, q in zip(xyz_a, xyz_b)
                                            for x, y in zip(p, q))
    energy['atom_count'] = len(xyz_a)
    energy['samples'] = len(left)
    return energy


def main(args):
    if args.steps not in (200, 5000):
        raise ValueError('Only bounded 200-step smoke or 5000-step A/B is supported')
    global FUSED, HASHES
    if args.candidate == 'graph-spread':
        FUSED, HASHES = GRAPH, GRAPH_HASHES
        label, candidate_flag = 'graph', 'SPIRAL_GPU_GRAPH_SPREAD'
    else:
        label, candidate_flag = 'fused', 'SPIRAL_GPU_FUSED_MAP_WEIGHTS'
    gmx = args.root / 'runtime/bin/gmx'
    tpr = args.root / 'data/esp-p6-72.tpr'
    if sha(gmx) != EXPECTED['runtime/bin/gmx'] or sha(tpr) != EXPECTED['data/esp-p6-72.tpr']:
        raise RuntimeError('FcRn executable or TPR changed')
    if {name: sha(FUSED / name) for name in HASHES} != HASHES:
        raise RuntimeError('Candidate binaries changed')
    links = run(['ldd', gmx], env={**os.environ, 'LD_LIBRARY_PATH': f'{FUSED}:{RUNTIME_LIBS}'})
    if 'not found' in links or linked_path(links, 'libgromacs.so.11') != (FUSED / 'libgromacs.so.11').resolve():
        raise RuntimeError('Wrong GROMACS core linked')
    assert_gpus_idle()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    modes = ('off', label) if args.steps == 200 else ('off', label, label, 'off')
    report = {'status': 'running', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'host': run(['hostname']).strip(), 'steps': args.steps, 'modes': modes,
              'gpu': args.gpu, 'cpu': args.cpu, 'tpr_sha256': sha(tpr),
              'gmx_sha256': sha(gmx), 'binary_sha256': HASHES,
              'candidate': args.candidate, 'candidate_flag': candidate_flag,
              'script_sha256': sha(Path(__file__)), 'rows': []}
    write_json(output / 'report.json', report)
    try:
        for index, mode in enumerate(modes, 1):
            row = one(mode, index, args.steps, output, gmx, tpr, args.gpu, args.cpu,
                      candidate_flag)
            report['rows'].append(row)
            write_json(output / 'report.json', report)
            print(f'{mode}: {row["ns_day"]:.3f} ns/day', flush=True)
        comparisons = []
        for i, j in (((0, 1),) if args.steps == 200 else ((0, 1), (3, 2))):
            comparisons.append(compare(report['rows'][i], report['rows'][j],
                                       output / f'{i+1:02d}-{modes[i]}' / 'run.gro',
                                       output / f'{j+1:02d}-{modes[j]}' / 'run.gro'))
        report['comparisons'] = comparisons
        report['dynamic_trajectories_close'] = all(
            c['max_coordinate_delta_nm'] <= 0.002 and
            c['potential_kj_mol'] <= 1 and c['total_kj_mol'] <= 1
            for c in comparisons)
        if args.steps == 5000:
            off = [r['ns_day'] for r in report['rows'] if r['mode'] == 'off']
            candidate = [r['ns_day'] for r in report['rows'] if r['mode'] == label]
            report['paired_ratios'] = [report['rows'][1]['ns_day'] / report['rows'][0]['ns_day'],
                                       report['rows'][2]['ns_day'] / report['rows'][3]['ns_day']]
            report['ratio_median'] = statistics.median(report['paired_ratios'])
            report['off_median_ns_day'] = statistics.median(off)
            report['candidate_median_ns_day'] = statistics.median(candidate)
        report['status'] = 'complete'
        report['completed_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'report.json', report)
        print(json.dumps({'comparisons': comparisons,
                          'ratio_median': report.get('ratio_median')}), flush=True)
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = repr(error)
        write_json(output / 'report.json', report)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--candidate', choices=('fused-map', 'graph-spread'),
                        default='fused-map')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--cpu', type=int, default=0)
    main(parser.parse_args())
