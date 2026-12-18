"""Crossed eight-V100 FcRn throughput comparison of stock PME and Spiral-MD."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


EXPECTED = {
    'runtime/bin/gmx': 'c6b40a14ae990f290a36a046030198681b507c20465d37ce07fee88a9b685e3c',
    'data/esp-p6-72.tpr': '8c1cc9f4270f1ffa8214c737339377f9388c566fefd3ca26f056c0e442d84d89',
    'data/pme-p4-288.tpr': '09e1d7f0a98734fbe5a35462288067ab85844f76a2230122c2d8fa46312e35d4',
}
SPIRAL_LIB = Path('/home/ubuntu/spiral-esp-audit/spiral-md-full-list-v1008-20260926/lib')
SPIRAL_HASHES = {
    'libgromacs.so.11': '60488762d4acf24311bfeb565de9ad1d8bf8729e313143038c043951a6d323fa',
    'libspiralesp.so': '013fe85aa9ca24941e9a27d6b5f27401647d51f45bd873de6a8a15586717e7a5',
    'libspiralpairlist.so': 'e77418bea68c4b9b9995f205fad79e9426f3aeca5ed5be5693a47925c651fe7f',
    'libmuparser.so.2': '2ec5423d5ae1ec7ffcabfa6c061ead74e05962687aa5a3e6916ca8a8a780f74d',
}
STOCK_GMX = Path('/home/ubuntu/opt/gromacs-2026.3-cuda/bin/gmx')
STOCK_LIB = Path('/home/ubuntu/opt/gromacs-2026.3-cuda/lib/libgromacs.so.11')
ESP_PLUGIN_DEP = Path('/home/ubuntu/spiral-esp-audit/spiral-md-full-list-runtime-20260926/libspiralesp.so')
PAIRLIST_PLUGIN_DEP = Path('/home/ubuntu/spiral-esp-audit/spiral-md-full-list-runtime-20260926/libspiralpairlist.so')
RUNTIME_LIBS = Path('/home/ubuntu/envs/gromacs-2026-cuda/lib')
STOCK_TOP = Path('/home/ubuntu/opt/gromacs-2026.3-cuda/share/gromacs/top')
GPU_IDS = tuple(range(8))
CPU_FOR_GPU = {0: 0, 1: 2, 2: 4, 3: 6, 4: 20, 5: 22, 6: 24, 7: 26}
GPU_NAME = 'Tesla V100-SXM2-32GB'
STEPS = 5000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def run(command, env=None, cwd=None, stdin=None, timeout=60):
    return subprocess.run([str(x) for x in command], env=env, cwd=cwd,
                          input=stdin, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=True, timeout=timeout).stdout


def linked_path(links, library):
    match = re.search(r'^\s*' + re.escape(library) + r'\s+=>\s+(\S+)', links, re.M)
    if not match:
        match = re.search(r'^\s*(/\S*' + re.escape(library) + r')\s+\(', links, re.M)
    return Path(match.group(1)).resolve() if match else None


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def gpu_snapshot():
    return run(['nvidia-smi', '--query-gpu=index,name,uuid,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits']).strip()


def assert_gpus_idle():
    rows = list(csv.reader(gpu_snapshot().splitlines(), skipinitialspace=True))
    if len(rows) != 8 or [int(row[0]) for row in rows] != list(range(8)):
        raise RuntimeError('Expected exactly eight visible GPUs')
    uuids = {}
    for row in rows:
        gpu = int(row[0])
        uuids[row[2]] = gpu
        if row[1] != GPU_NAME:
            raise RuntimeError('Unexpected GPU model: ' + ','.join(row))
        # V100 utilization telemetry can flicker at 1-2% while no process owns memory.
        if gpu in GPU_IDS and (int(row[3]) > 16 or int(row[4]) > 5):
            raise RuntimeError('A GPU is busy or unexpected: ' + ','.join(row))
    apps = run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                '--format=csv,noheader']).strip()
    if apps and 'No running processes found' not in apps:
        for app in csv.reader(apps.splitlines(), skipinitialspace=True):
            if app and uuids.get(app[0]) in GPU_IDS:
                raise RuntimeError('Existing compute process detected: ' + ','.join(app))


def wait_gpus_idle(timeout=30):
    until = time.monotonic() + timeout
    while True:
        try:
            assert_gpus_idle()
            return
        except RuntimeError:
            if time.monotonic() >= until:
                raise
            time.sleep(0.5)


def cpu_counters():
    result = {}
    for line in Path('/proc/stat').read_text().splitlines():
        fields = line.split()
        if fields[0].startswith('cpu') and fields[0][3:].isdigit():
            values = list(map(int, fields[1:]))
            idle = values[3] + (values[4] if len(values) > 4 else 0)
            result[int(fields[0][3:])] = (sum(values), idle)
    return result


def cpu_util(before, after):
    result = {}
    for cpu in (CPU_FOR_GPU[gpu] for gpu in GPU_IDS):
        total = after[cpu][0] - before[cpu][0]
        idle = after[cpu][1] - before[cpu][1]
        result[str(cpu)] = 100 * (1 - idle / total) if total > 0 else None
    return result


def energy_rows(path):
    text = path.read_text()
    legends = dict(re.findall(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', text))
    if legends != {'0': 'Potential', '1': 'Total Energy', '2': 'Temperature'}:
        raise ValueError('Unexpected energy terms: ' + str(legends))
    rows = [[float(x) for x in line.split()] for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith(('#', '@'))]
    if len(rows) != 51 or any(len(row) != 4 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError('Expected 51 finite energy rows in ' + str(path))
    return rows


def variants_for(round_index):
    esp_even = round_index == 0
    return {gpu: ('esp' if ((gpu % 2 == 0) == esp_even) else 'stock')
            for gpu in GPU_IDS}


def main(args):
    global GPU_IDS
    GPU_IDS = tuple(args.gpu_ids)
    if not GPU_IDS or len(set(GPU_IDS)) != len(GPU_IDS) or any(gpu not in CPU_FOR_GPU for gpu in GPU_IDS):
        raise ValueError('GPU ids must be unique values from 0 to 7')
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    expected_artifacts = dict(EXPECTED)
    expected_hashes = {}
    for relative, expected in expected_artifacts.items():
        actual = sha(root / relative)
        if actual != expected:
            raise ValueError(f'Artifact hash mismatch for {relative}: {actual}')
        expected_hashes[relative] = actual
    for name, expected in SPIRAL_HASHES.items():
        actual = sha(SPIRAL_LIB / name)
        if actual != expected:
            raise ValueError(f'Spiral-MD library mismatch for {name}: {actual}')
        expected_hashes['spiral/' + name] = actual
    if not ESP_PLUGIN_DEP.is_file() or sha(ESP_PLUGIN_DEP) != SPIRAL_HASHES['libspiralesp.so']:
        raise ValueError('Exact absolute ESP plugin dependency is missing or changed')
    if not PAIRLIST_PLUGIN_DEP.is_file() or sha(PAIRLIST_PLUGIN_DEP) != SPIRAL_HASHES['libspiralpairlist.so']:
        raise ValueError('Exact absolute pair-list plugin dependency is missing or changed')
    expected_hashes['compat_absolute_esp_plugin'] = sha(ESP_PLUGIN_DEP)
    expected_hashes['compat_absolute_pairlist_plugin'] = sha(PAIRLIST_PLUGIN_DEP)
    stock_hashes = {'executable': sha(STOCK_GMX), 'libgromacs': sha(STOCK_LIB)}
    if not (STOCK_GMX.is_file() and STOCK_LIB.is_file() and STOCK_TOP.is_dir() and RUNTIME_LIBS.is_dir()):
        raise FileNotFoundError('Stock GROMACS runtime is incomplete')

    esp_gmx = root / 'runtime/bin/gmx'
    esp_lib = SPIRAL_LIB
    esp_env = {
        'LD_LIBRARY_PATH': f'{esp_lib}:{RUNTIME_LIBS}',
        'GMXLIB': str(STOCK_TOP),
    }
    stock_env = {
        'LD_LIBRARY_PATH': str(RUNTIME_LIBS),
        'GMXLIB': str(STOCK_TOP),
    }
    for engine, executable, env, expected_lib in (
        ('esp', esp_gmx, esp_env, str(esp_lib / 'libgromacs.so.11')),
            ('stock', STOCK_GMX, stock_env, str(STOCK_LIB))):
        check_env = {**env, 'CUDA_VISIBLE_DEVICES': '0'}
        links = run(['ldd', executable], env=check_env)
        expected_path = Path(expected_lib).resolve()
        resolved_gromacs = linked_path(links, 'libgromacs.so.11')
        if 'not found' in links or resolved_gromacs != expected_path:
            raise RuntimeError(f'Wrong or incomplete {engine} library resolution:\n{links}')
        if engine == 'esp':
            resolved_plugin = linked_path(links, 'libspiralesp.so')
            if (resolved_plugin is None or
                    sha(resolved_plugin) != SPIRAL_HASHES['libspiralesp.so']):
                raise RuntimeError('Wrong absolute ESP plugin resolution:\n' + links)
            pairlist_plugin = linked_path(links, 'libspiralpairlist.so')
            if (pairlist_plugin is None or
                    sha(pairlist_plugin) != SPIRAL_HASHES['libspiralpairlist.so']):
                raise RuntimeError('Wrong absolute pair-list plugin resolution:\n' + links)
            for library in ('libmuparser.so.2',):
                if linked_path(links, library) != (esp_lib / library).resolve():
                    raise RuntimeError(f'Wrong ESP dependency resolution for {library}:\n{links}')
        version = run([executable, '--version'], env=check_env)
        if 'GPU support:         CUDA' not in version:
            raise RuntimeError(engine + ' runtime lacks CUDA support')
        (output / f'{engine}-version.txt').write_text(version)
        (output / f'{engine}-ldd.txt').write_text(links)
    if 'GROMACS version:     2026.0' not in (output / 'esp-version.txt').read_text():
        raise RuntimeError('Unexpected ESP engine version')
    if 'GROMACS version:     2026.3' not in (output / 'stock-version.txt').read_text():
        raise RuntimeError('Unexpected stock engine version')

    assert_gpus_idle()
    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'running',
        'scope': f'{len(GPU_IDS)} independent single-GPU FcRn trajectories per block; full-list Spiral-MD and stock GPU PME crossed over on each selected GPU',
        'host': run(['hostname']).strip(),
        'plan': {
            'host_gpu_count': 8, 'gpu_count': len(GPU_IDS), 'gpus': list(GPU_IDS),
            'excluded_gpu_ids': sorted(set(range(8)) - set(GPU_IDS)), 'gpu_name': GPU_NAME,
            'rounds': 2,
            'replicas_per_engine_per_round': {
                str(i): {v: sum(1 for x in variants_for(i).values() if x == v)
                         for v in ('stock', 'esp')} for i in range(2)},
            'steps_per_run': STEPS, 'dt_ps': 0.002, 'simulated_ps_per_run': 10,
            'reset_step': 500, 'mpi_ranks': 1, 'openmp_threads': 1,
            'cpu_per_gpu': CPU_FOR_GPU, 'trajectory_output': False,
            'output_interval_steps': 100,
            'mapping': {f'round{i}': variants_for(i) for i in range(2)},
        },
        'configuration': {
            'esp': {'version': '2026.0', 'pme_order': 6, 'mesh': [72, 72, 72],
                    'rtol': 1e-5, 'tpr_sha256': expected_hashes['data/esp-p6-72.tpr']},
            'stock': {'version': '2026.3', 'pme_order': 4, 'mesh': [288, 288, 288],
                      'rtol': 1e-6, 'tpr_sha256': expected_hashes['data/pme-p4-288.tpr']},
            'frozen_frame_engineering_gate': 1e-4,
            'gate_authorities': {
                'esp': '54fb42c47e69785ec20cd48bd61dcc7ad59d1d5b9e3598e3efc8a06ea8bd6efd',
                'stock_pme_screen': 'de54ac60f1165dae5656bc344546dbdba4f14db43fb5dce149273c4202a54958',
            },
        },
        'artifact_sha256': {**expected_hashes, 'stock_gmx': stock_hashes},
        'benchmark_script_sha256': sha(Path(__file__)),
        'legacy_anchor': {
            'reported_ns_day': 179.235, 'repeat_median_ns_day': 175.758,
            'note': 'Legacy native 2026.3, one SXM2 V100, eight OpenMP threads, standard PME grid and sparse output; not the matched-accuracy one-thread configuration measured here.'
        },
        'preflight': {'gpu_snapshot': gpu_snapshot(),
                      'gpu_processes': run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                                            '--format=csv,noheader']).strip(),
                      'uptime': run(['uptime']).strip(),
                      'cpu_processes': run(['ps', '-eo', 'user,pid,psr,pcpu,comm', '--sort=-pcpu']).splitlines()[:12]},
        'limitations': [
            'Excluded GPUs and their existing processes are left untouched: ' +
            str(sorted(set(range(8)) - set(GPU_IDS))),
            'Replica counts per engine are recorded for each round; every selected GPU runs both engines once.',
            'This measures independent-replica throughput, not one trajectory strong scaling across eight GPUs.',
            'Each trajectory is 10 ps and has no continuous trajectory output; this is a throughput test, not pocket sampling.',
            'The PME and ESP meshes differ but both passed the same 1e-4 three-frame engineering gate.',
            'The full GPU pair list passed the three-frame gate on V100 PCIe and a bounded V100-SXM2 smoke; this test checks full MD but is not long-trajectory physical validation.',
            'Engines differ by version and CPU SIMD (stock AVX-512, ESP AVX2); result is an implementation comparison, not pure algorithm attribution.',
            'Legacy 179.235/175.758 ns/day is not directly comparable because its PME settings, thread count and output cadence differ.',
        ],
        'groups': [],
    }
    write_json(output / 'report.json', report)

    def execute_group(name, round_index, steps, reset_step=None):
        wait_gpus_idle()
        mapping = variants_for(round_index)
        group_dir = output / name
        group_dir.mkdir()
        before_gpu = gpu_snapshot()
        before_cpu = cpu_counters()
        tasks = []
        for gpu in GPU_IDS:
            variant = mapping[gpu]
            folder = group_dir / f'gpu{gpu}-{variant}'
            folder.mkdir()
            env = dict(os.environ)
            for key in list(env):
                if key.startswith(('GMX_', 'SPIRAL_', 'OMP_', 'KMP_', 'GOMP_')):
                    env.pop(key)
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE',
                       OMP_PROC_BIND='FALSE', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       GMX_MAXBACKUP='-1')
            executable = esp_gmx if variant == 'esp' else STOCK_GMX
            tpr = root / ('data/esp-p6-72.tpr' if variant == 'esp' else 'data/pme-p4-288.tpr')
            if variant == 'esp':
                env.update(esp_env)
                env.update(SPIRAL_GPU_NATIVE='1', SPIRAL_GPU_SHORT_RANGE='1',
                           SPIRAL_GPU_FAST_WRAP='1', SPIRAL_MD_GPU_FULL_LIST='1',
                           SPIRAL_GPU_MD_EXPERIMENT='1', SPIRAL_GPU_FCRN_EXPERIMENT='1',
                           SPIRAL_GPU_NATIVE_DIR=str(folder), SPIRAL_GPU_AUDIT_DIR=str(folder))
                if steps == STEPS:
                    env['SPIRAL_GPU_BENCHMARK_STEPS'] = str(STEPS)
            else:
                env.update(stock_env)
            if env.get('CUDA_VISIBLE_DEVICES') != str(gpu):
                raise RuntimeError(f'GPU{gpu} visibility was overwritten before launch')
            command = [executable, 'mdrun', '-s', tpr, '-deffnm', folder / 'run',
                       '-nsteps', str(steps), '-ntmpi', '1', '-ntomp', '1',
                       '-nb', 'gpu', '-pme', 'gpu', '-bonded', 'gpu', '-update', 'gpu',
                       '-gpu_id', '0', '-pin', 'off', '-notunepme', '-nstlist', '20']
            if reset_step is not None:
                command += ['-resetstep', str(reset_step)]
            command = ['taskset', '-c', str(CPU_FOR_GPU[gpu]), *map(str, command)]
            entry = {'gpu': gpu, 'cpu': CPU_FOR_GPU[gpu], 'variant': variant,
                     'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES'],
                     'command': command, 'tpr_sha256': sha(tpr),
                     'start_utc': datetime.now(timezone.utc).isoformat()}
            (folder / 'command.json').write_text(json.dumps(entry, indent=2) + '\n')
            output_handle = (folder / 'mdrun.log').open('w')
            started = time.monotonic()
            process = subprocess.Popen(command, cwd=folder, env=env, stdout=output_handle,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            entry['pid'] = process.pid
            tasks.append((entry, folder, env, executable, process, output_handle, started))
        deadline = time.monotonic() + (180 if steps == STEPS else 120)
        expected_pid_gpu = {task[4].pid: task[0]['gpu'] for task in tasks}
        uuid_gpu = {row[2]: int(row[0]) for row in csv.reader(before_gpu.splitlines(), skipinitialspace=True)}
        observed_pid_gpu = {}
        next_device_sample = time.monotonic()
        try:
            while any(task[4].poll() is None for task in tasks):
                if time.monotonic() > deadline:
                    raise TimeoutError(name + ' exceeded its wall-time limit')
                if steps == STEPS and len(observed_pid_gpu) < len(tasks) and time.monotonic() >= next_device_sample:
                    apps = run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                '--format=csv,noheader']).strip()
                    for app in csv.reader(apps.splitlines(), skipinitialspace=True):
                        if len(app) < 2 or not app[1].isdigit():
                            continue
                        pid = int(app[1])
                        if pid in expected_pid_gpu:
                            actual_gpu = uuid_gpu[app[0]]
                            if actual_gpu != expected_pid_gpu[pid]:
                                raise RuntimeError(f'PID {pid} ran on GPU{actual_gpu}, expected GPU{expected_pid_gpu[pid]}')
                            observed_pid_gpu[pid] = actual_gpu
                    next_device_sample = time.monotonic() + 1
                time.sleep(0.25)
            if steps == STEPS and set(observed_pid_gpu) != set(expected_pid_gpu):
                missing = sorted(set(expected_pid_gpu) - set(observed_pid_gpu))
                raise RuntimeError(f'Physical GPU assignment was not observed for PIDs {missing}')
        except BaseException:
            for task in tasks:
                if task[4].poll() is None:
                    task[4].terminate()
            for task in tasks:
                task[4].wait(timeout=10)
            raise
        for task in tasks:
            task[5].close()
        after_cpu = cpu_counters()
        after_gpu = gpu_snapshot()
        rows = []
        for entry, folder, env, executable, process, handle, started in tasks:
            if process.returncode != 0:
                raise RuntimeError(f"{entry['variant']} GPU{entry['gpu']} failed:\n" +
                                   (folder / 'mdrun.log').read_text()[-5000:])
            stdout = (folder / 'mdrun.log').read_text()
            log = (folder / 'run.log').read_text()
            if 'Finished mdrun' not in log or 'LINCS WARNING' in stdout + log:
                raise RuntimeError(f"Incomplete run or LINCS warning: {folder}")
            for marker in ('PME tasks will do all aspects on the GPU',
                           'will update and constrain coordinates on the GPU'):
                if marker not in stdout:
                    raise RuntimeError(f'Missing expected GPU path in {folder}')
            if 'Using 1 OpenMP thread' not in stdout:
                raise RuntimeError(f'Unexpected OpenMP thread count in {folder}')
            perf = re.search(r'Performance:\s+([\d.]+)', stdout)
            timing = re.search(r'Time:\s+([\d.]+)\s+([\d.]+)', stdout)
            if not perf or not timing:
                raise RuntimeError('Missing GROMACS timing in ' + str(folder))
            row = dict(entry)
            row.update(ns_day=float(perf[1]), gromacs_core_seconds=float(timing[1]),
                       gromacs_wall_seconds=float(timing[2]),
                       process_wall_seconds=time.monotonic() - started,
                       run_log_sha256=sha(folder / 'run.log'),
                       stdout_sha256=sha(folder / 'mdrun.log'),
                       final_gro_sha256=sha(folder / 'run.gro'),
                       final_gro_bytes=(folder / 'run.gro').stat().st_size)
            if entry['variant'] == 'esp':
                if 'Spiral-MD GPU full list active' not in stdout or 'SPIRAL native fast-wrap enabled' not in stdout:
                    raise RuntimeError('Spiral-MD full-list or fast-wrap marker missing: ' + str(folder))
                receipt_path = folder / f'native-{steps + 1}.json'
                receipt = json.loads(receipt_path.read_text())
                if (receipt.get('order'), receipt.get('mesh'), receipt.get('frame')) != (6, [72] * 3, steps + 1):
                    raise RuntimeError('ESP receipt mismatch: ' + str(receipt_path))
                if receipt.get('configured_step_limit') != (STEPS if steps == STEPS else 200):
                    raise RuntimeError('ESP step guard receipt mismatch')
                row.update(native_receipt=receipt, native_receipt_sha256=sha(receipt_path))
            elif 'SPIRAL native' in stdout + log:
                raise RuntimeError('ESP code unexpectedly appeared in stock run')
            if steps == STEPS:
                energy_path = folder / 'energy.xvg'
                energy = run([executable, 'energy', '-f', folder / 'run.edr', '-o', energy_path, '-dp'],
                             env=env, cwd=folder,
                             stdin='Potential\nTotal-Energy\nTemperature\n\n')
                (folder / 'energy.log').write_text(energy)
                values = energy_rows(energy_path)
                row['energy_first_last'] = [values[0], values[-1]]
                row['energy_sha256'] = sha(energy_path)
            rows.append(row)
        group = {'name': name, 'round_index': round_index,
                 'mapping': {str(k): v for k, v in mapping.items()},
                 'observed_pid_gpu': {str(k): v for k, v in observed_pid_gpu.items()},
                 'started_utc': min(row['start_utc'] for row in rows),
                 'gpu_before': before_gpu, 'gpu_after': after_gpu,
                 'cpu_busy_percent': cpu_util(before_cpu, after_cpu), 'rows': rows}
        report['groups'].append(group)
        report['status'] = 'running'
        write_json(output / 'report.json', report)
        return group

    try:
        execute_group('pilot-20', 0, 20)
        execute_group('block-1', 0, STEPS, 500)
        execute_group('block-2', 1, STEPS, 500)
        stock = [row['ns_day'] for group in report['groups'] if group['name'].startswith('block-')
                 for row in group['rows'] if row['variant'] == 'stock']
        esp = [row['ns_day'] for group in report['groups'] if group['name'].startswith('block-')
               for row in group['rows'] if row['variant'] == 'esp']
        per_gpu = {}
        for gpu in GPU_IDS:
            samples = [row for group in report['groups'] if group['name'].startswith('block-')
                       for row in group['rows'] if row['gpu'] == gpu]
            rates = {row['variant']: row['ns_day'] for row in samples}
            per_gpu[str(gpu)] = {'stock_ns_day': rates['stock'], 'esp_ns_day': rates['esp'],
                                 'esp_to_stock_ratio': rates['esp'] / rates['stock']}
        block_totals = {}
        for group in report['groups']:
            if group['name'].startswith('block-'):
                block_totals[group['name']] = {
                    variant: sum(row['ns_day'] for row in group['rows'] if row['variant'] == variant)
                    for variant in ('stock', 'esp')}
        stock_median = statistics.median(stock)
        esp_median = statistics.median(esp)
        report['summary'] = {
            'runs_per_engine': len(stock), 'stock_per_gpu_median_ns_day': stock_median,
            'esp_per_gpu_median_ns_day': esp_median,
            'stock_per_gpu_range_ns_day': [min(stock), max(stock)],
            'esp_per_gpu_range_ns_day': [min(esp), max(esp)],
            'per_gpu_median_paired_ratio': statistics.median(v['esp_to_stock_ratio'] for v in per_gpu.values()),
            'ratio_of_medians': esp_median / stock_median,
            'gain_percent_per_gpu': 100 * (esp_median / stock_median - 1),
            'concurrent_aggregate_ns_day_by_block': block_totals,
            'run_count_by_engine_and_block': {
                group['name']: {variant: sum(row['variant'] == variant for row in group['rows'])
                                for variant in ('stock', 'esp')}
                for group in report['groups'] if group['name'].startswith('block-')},
            'per_gpu_pairs': per_gpu,
        }
        report['status'] = 'complete'
        report['completed_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'report.json', report)
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = repr(error)
        report['failed_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'report.json', report)
        raise
    print(json.dumps(report['summary'], indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-ids', type=int, nargs='+', default=list(range(8)))
    main(parser.parse_args())
