"""Sequential 100-ps FcRn NVE benchmark: stock GPU PME versus Spiral-MD."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

from benchmark_spiral_md_v1008 import (
    EXPECTED, RUNTIME_LIBS, SPIRAL_HASHES, SPIRAL_LIB, STOCK_GMX, STOCK_LIB,
    STOCK_TOP, assert_gpus_idle, gpu_snapshot, linked_path, run, sha, write_json,
)


LONG = Path('/home/ubuntu/spiral-esp-audit/spiral-md-long50k-v1008-20260926')
LONG_CORE_SHA = '1142a3fbaf86be64b9b3ede655bfb2751e74f6299ec2caec1237fd43f94e78ae'
TPR_HASHES = {
    'spiral': 'bc9e2d10bf2fbf4499b9e5cea221042e7f2e6a309c2a83efccfdeffb33d91917',
    'stock': '5e757ffe7146de7ebbcf71aaea0fadc978456316980caff54fc13d573b556ee9',
}
ATOM_COUNT = 116766
STEPS = 50000


def energy_rows(path):
    text = path.read_text()
    legends = dict(re.findall(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', text))
    if legends != {'0': 'Potential', '1': 'Total Energy', '2': 'Temperature'}:
        raise ValueError('Unexpected energy terms: ' + str(legends))
    rows = [[float(value) for value in line.split()] for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith(('#', '@'))]
    if len(rows) != 501 or any(len(row) != 4 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError('Expected 501 finite NVE energy rows')
    if abs(rows[0][0]) > 1e-6 or abs(rows[-1][0] - 100) > 1e-5:
        raise ValueError('NVE energy samples do not cover 0-100 ps')
    return rows


def physical_gpu_for_pid(pid, snapshot):
    uuid_gpu = {fields[2]: int(fields[0]) for fields in
                csv.reader(snapshot.splitlines(), skipinitialspace=True)}
    apps = run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                '--format=csv,noheader']).strip()
    for fields in csv.reader(apps.splitlines(), skipinitialspace=True):
        if len(fields) >= 2 and fields[1].isdigit() and int(fields[1]) == pid:
            return uuid_gpu[fields[0]]
    return None


def run_one(mode, folder, gmx, tpr, gpu, cpu, common_env):
    assert_gpus_idle()
    folder.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('GMX_', 'SPIRAL_', 'OMP_', 'KMP_', 'GOMP_', 'MKL_'))}
    env.update(common_env)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
               OMP_DYNAMIC='FALSE', OMP_PROC_BIND='FALSE',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', GMX_MAXBACKUP='-1')
    if mode == 'spiral':
        env.update(SPIRAL_GPU_NATIVE='1', SPIRAL_GPU_SHORT_RANGE='1',
                   SPIRAL_GPU_FAST_WRAP='1', SPIRAL_MD_GPU_FULL_LIST='1',
                   SPIRAL_GPU_MD_EXPERIMENT='1', SPIRAL_GPU_FCRN_EXPERIMENT='1',
                   SPIRAL_GPU_BENCHMARK_STEPS=str(STEPS),
                   SPIRAL_GPU_NATIVE_DIR=str(folder), SPIRAL_GPU_AUDIT_DIR=str(folder))
    command = ['taskset', '-c', str(cpu), str(gmx), 'mdrun', '-s', str(tpr),
               '-deffnm', str(folder / 'run'), '-nsteps', str(STEPS),
               '-ntmpi', '1', '-ntomp', '1', '-nb', 'gpu', '-pme', 'gpu',
               '-bonded', 'gpu', '-update', 'gpu', '-gpu_id', '0', '-pin', 'off',
               '-notunepme', '-nstlist', '20', '-resetstep', '5000']
    row = {'mode': mode, 'gpu': gpu, 'cpu': cpu, 'command': command,
           'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES'],
           'tpr_sha256': sha(tpr), 'start_utc': datetime.now(timezone.utc).isoformat(),
           'gpu_before': gpu_snapshot(), 'uptime_before': run(['uptime']).strip()}
    (folder / 'command.json').write_text(json.dumps(row, indent=2) + '\n')
    start = time.monotonic()
    observed_gpu = None
    with (folder / 'mdrun.log').open('w') as stream:
        process = subprocess.Popen(command, cwd=folder, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        row['pid'] = process.pid
        try:
            next_sample = time.monotonic()
            while process.poll() is None:
                if time.monotonic() - start > 1200:
                    raise TimeoutError(f'{mode} exceeded 20 minutes')
                if observed_gpu is None and time.monotonic() >= next_sample:
                    observed_gpu = physical_gpu_for_pid(process.pid, gpu_snapshot())
                    if observed_gpu is not None and observed_gpu != gpu:
                        raise RuntimeError(f'{mode} ran on GPU{observed_gpu}, expected GPU{gpu}')
                    next_sample = time.monotonic() + 1
                time.sleep(0.5)
            if observed_gpu is None:
                raise RuntimeError(f'Physical GPU assignment not observed for {mode}')
        except BaseException:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
            raise
    if process.returncode != 0:
        raise RuntimeError(f'{mode} exited {process.returncode}: ' +
                           (folder / 'mdrun.log').read_text(errors='replace')[-4000:])
    stdout = (folder / 'mdrun.log').read_text(errors='replace')
    log = (folder / 'run.log').read_text(errors='replace')
    if 'Finished mdrun' not in log or 'LINCS WARNING' in stdout + log:
        raise RuntimeError(f'{mode} incomplete or LINCS warning')
    for marker in ('PME tasks will do all aspects on the GPU',
                   'will update and constrain coordinates on the GPU',
                   'Using 1 OpenMP thread'):
        if marker not in stdout:
            raise RuntimeError(f'{mode} missing GPU/thread marker: {marker}')
    performance = re.search(r'Performance:\s+([\d.]+)', log)
    if not performance:
        raise RuntimeError(f'{mode} missing GROMACS ns/day')
    if mode == 'spiral':
        if ('Spiral-MD GPU full list active' not in stdout
                or 'SPIRAL native fast-wrap enabled' not in stdout):
            raise RuntimeError('Spiral-MD full-list path was not active')
        receipt = folder / 'native-50001.json'
        data = json.loads(receipt.read_text())
        if (data.get('frame'), data.get('configured_step_limit'), data.get('order'), data.get('mesh')) != (
                50001, STEPS, 6, [72, 72, 72]):
            raise RuntimeError('Long-run native ESP receipt mismatch')
        row['native_receipt_sha256'] = sha(receipt)
        row['native_receipt'] = data
    elif 'SPIRAL native' in stdout + log:
        raise RuntimeError('Stock run unexpectedly entered Spiral-MD code')
    energy_path = folder / 'energy.xvg'
    energy_output = run([gmx, 'energy', '-f', folder / 'run.edr',
                         '-o', energy_path, '-dp'], env=env, cwd=folder,
                        stdin='Potential\nTotal-Energy\nTemperature\n\n', timeout=120)
    (folder / 'energy.log').write_text(energy_output)
    values = energy_rows(energy_path)
    drift = values[-1][2] - values[0][2]
    row.update(pid_gpu_observed=observed_gpu, ns_day=float(performance[1]),
               process_wall_seconds=time.monotonic() - start,
               energy_first_last=[values[0], values[-1]],
               total_energy_drift_kj_mol=drift,
               drift_kj_mol_ps_atom=drift / (100 * ATOM_COUNT),
               temperature_range_k=[min(value[3] for value in values),
                                    max(value[3] for value in values)],
               energy_sha256=sha(energy_path),
               final_gro_sha256=sha(folder / 'run.gro'),
               run_log_sha256=sha(folder / 'run.log'),
               stdout_sha256=sha(folder / 'mdrun.log'),
               gpu_after=gpu_snapshot(), uptime_after=run(['uptime']).strip())
    assert_gpus_idle()
    return row


def main(args):
    root = args.root.resolve()
    output = args.output.resolve()
    esp_gmx = root / 'runtime/bin/gmx'
    if sha(esp_gmx) != EXPECTED['runtime/bin/gmx']:
        raise ValueError('Spiral-MD executable changed')
    if sha(LONG / 'libgromacs.so.11') != LONG_CORE_SHA:
        raise ValueError('50k-step core changed')
    for name, expected in SPIRAL_HASHES.items():
        if sha(SPIRAL_LIB / name) != expected:
            raise ValueError('Spiral-MD dependency changed: ' + name)
    if sha(STOCK_GMX) != 'f255bd8e9dc3046639d3f304dd18d6eadf4f051ced085e6c51c9ce69a1729c1a':
        raise ValueError('Stock executable changed')
    if sha(STOCK_LIB) != '8e3912963f00f0a00555c56fb2fd4b1b1379ac70918fa302d5c403570101be92':
        raise ValueError('Stock core changed')
    tprs = {'stock': LONG / 'tpr/pme-p4-288-50k.tpr',
            'spiral': LONG / 'tpr/esp-p6-72-50k.tpr'}
    for mode, tpr in tprs.items():
        if sha(tpr) != TPR_HASHES[mode]:
            raise ValueError(mode + ' TPR changed')
    configs = {'stock': (STOCK_GMX, {'LD_LIBRARY_PATH': str(RUNTIME_LIBS),
                                     'GMXLIB': str(STOCK_TOP)}),
               'spiral': (esp_gmx, {'LD_LIBRARY_PATH': f'{LONG}:{RUNTIME_LIBS}',
                                   'GMXLIB': str(STOCK_TOP)})}
    for mode, (gmx, custom_env) in configs.items():
        links = run(['ldd', gmx], env={**os.environ, **custom_env})
        wanted = LONG / 'libgromacs.so.11' if mode == 'spiral' else STOCK_LIB
        if 'not found' in links or linked_path(links, 'libgromacs.so.11') != wanted.resolve():
            raise RuntimeError(mode + ' loaded wrong GROMACS core')
    assert_gpus_idle()
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'FcRn 100-ps NVE sequential stock then Spiral-MD on same V100-SXM2/CPU',
              'host': run(['hostname']).strip(),
              'configuration': {'steps': STEPS, 'dt_ps': 0.002, 'atoms': ATOM_COUNT,
                                'gpu': args.gpu, 'cpu': args.cpu, 'reset_step': 5000,
                                'modes': ['stock', 'spiral'],
                                'core_sha256': LONG_CORE_SHA,
                                'tpr_sha256': TPR_HASHES,
                                'script_sha256': sha(Path(__file__))},
              'rows': [],
              'limitations': ['NVE drift is measured, not pre-accepted as physically valid.',
                              'ESP p6/72 and stock PME p4/288 passed the earlier 1e-4 three-frame static gate but differ in algorithm and GROMACS version.',
                              '100 ps does not sample FcRn pocket dynamics.']}
    write_json(output / 'report.json', report)
    try:
        for mode in ('stock', 'spiral'):
            gmx, env = configs[mode]
            row = run_one(mode, output / mode, gmx, tprs[mode], args.gpu, args.cpu, env)
            report['rows'].append(row)
            write_json(output / 'report.json', report)
            print(f'{mode}: {row["ns_day"]:.3f} ns/day; NVE drift {row["drift_kj_mol_ps_atom"]:.6g} kJ/mol/ps/atom', flush=True)
        report['summary'] = {'spiral_over_stock_ns_day': report['rows'][1]['ns_day'] /
                             report['rows'][0]['ns_day']}
        report['status'] = 'complete'
        report['completed_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'report.json', report)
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
