"""Replay accepted FcRn timing inputs at equal CPU affinity and one OpenMP thread."""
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

from benchmark_fcrn_equal_accuracy import performance, snapshot
from validate_fcrn_native_p6 import environment, run
from validate_fcrn_esp_force_gate import sha
from screen_fcrn_stock_gpu_pme import stock_env, idle


def cpu_set(value):
    result = set()
    for token in value.split(','):
        if not re.fullmatch(r'\d+(?:-\d+)?', token):
            raise ValueError('Invalid CPU list')
        ends = [int(v) for v in token.split('-')]
        first, last = ends[0], ends[-1]
        if last < first: raise ValueError('Reversed CPU range')
        result.update(range(first, last + 1))
    return result


def cpu_counters():
    counters = {}
    for line in Path('/proc/stat').read_text().splitlines():
        fields = line.split()
        if re.fullmatch(r'cpu\d+', fields[0]):
            ticks = list(map(int, fields[1:9]))
            counters[int(fields[0][3:])] = (sum(ticks), ticks[3] + ticks[4])
    return counters


def utilization(before, after):
    result = {}
    for cpu in before.keys() & after.keys():
        total = after[cpu][0] - before[cpu][0]
        idle_ticks = after[cpu][1] - before[cpu][1]
        if total <= 0: raise ValueError('Empty CPU sample')
        result[cpu] = 100 * (total - idle_ticks) / total
    return result


def inspect_cpus(candidates):
    allowed = os.sched_getaffinity(0)
    if not candidates <= allowed: raise ValueError('CPU candidates outside current affinity')
    samples = []
    before = cpu_counters()
    for _ in range(2):
        time.sleep(3)
        after = cpu_counters(); samples.append(utilization(before, after)); before = after
    rows = []
    for cpu in sorted(candidates):
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        siblings = cpu_set((topology / 'thread_siblings_list').read_text().strip())
        busy = [sum(sample[s] for s in siblings) for sample in samples]
        rows.append({'cpu': cpu, 'siblings': sorted(siblings),
                     'logical_busy_percent': [sample[cpu] for sample in samples],
                     'sibling_sum_busy_percent': busy,
                     'max_sibling_sum_busy_percent': max(busy)})
    rows.sort(key=lambda r: (r['max_sibling_sum_busy_percent'], max(r['logical_busy_percent']), r['cpu']))
    return {'created_utc': datetime.now(timezone.utc).isoformat(), 'sample_seconds': [3, 3],
            'selection': 'minimum worst sampled physical-core occupancy, then logical CPU occupancy',
            'rows': rows, 'selected_cpu': rows[0]['cpu'],
            'quiet_core_observed': rows[0]['max_sibling_sum_busy_percent'] <= 20}


def replay_command(original, prefix):
    command = list(original)
    required = {'-nsteps': '5000', '-resetstep': '500', '-ntmpi': '1', '-nb': 'gpu',
                '-pme': 'gpu', '-bonded': 'gpu', '-update': 'gpu', '-pin': 'off', '-nstlist': '20'}
    for key, value in required.items():
        if command.count(key) != 1 or command[command.index(key) + 1] != value:
            raise ValueError('Unexpected prior command: ' + key)
    for key, value in (('-ntomp', '1'), ('-deffnm', str(prefix))):
        if command.count(key) != 1: raise ValueError('Ambiguous command option: ' + key)
        command[command.index(key) + 1] = value
    return command


def process_sample(pid, cpu):
    proc = Path('/proc') / str(pid)
    try:
        status = proc.joinpath('status').read_text()
        affinity = re.search(r'^Cpus_allowed_list:\s*(\S+)', status, re.M)[1]
        if cpu_set(affinity) != {cpu}: raise ValueError('Process escaped CPU affinity')
        runtime, waiting, slices = map(int, proc.joinpath('schedstat').read_text().split())
        thread_affinities = {}
        for task in proc.joinpath('task').iterdir():
            try:
                text = (task / 'status').read_text()
                value = re.search(r'^Cpus_allowed_list:\s*(\S+)', text, re.M)[1]
                if cpu_set(value) != {cpu}: raise ValueError('Thread escaped CPU affinity')
                thread_affinities[task.name] = value
            except (FileNotFoundError, ProcessLookupError):
                pass
        return {'main_runtime_seconds': runtime / 1e9, 'main_runqueue_wait_seconds': waiting / 1e9,
                'main_timeslices': slices, 'threads': len(thread_affinities), 'affinity': affinity}
    except (FileNotFoundError, ProcessLookupError):
        return None


def timed_run(command, env, folder, cpu):
    started = time.monotonic(); samples = []
    with (folder / 'mdrun.log').open('w') as log:
        process = subprocess.Popen(command, env=env, cwd=folder, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    code = process.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    sample = process_sample(process.pid, cpu)
                    if sample: samples.append(dict(elapsed_seconds=time.monotonic() - started, **sample))
                    if time.monotonic() - started > 300: raise TimeoutError('Bounded MD timeout')
        except BaseException:
            process.kill(); process.wait()
            raise
    elapsed = time.monotonic() - started
    (folder / 'scheduler-samples.json').write_text(json.dumps(samples, indent=2) + '\n')
    if code != 0: raise RuntimeError((folder / 'mdrun.log').read_text()[-5000:])
    if not samples: raise ValueError('No affinity/scheduler samples')
    return elapsed, samples


def timers(text):
    result = {}
    for name in ('Neighbor search', 'PME GPU mesh', 'Wait GPU state copy', 'Kinetic energy'):
        match = re.search(r'^\s*' + re.escape(name) + r'\s+\d+\s+\d+\s+(\d+)\s+([\d.]+)', text, re.M)
        if not match: raise ValueError('Missing activity timer: ' + name)
        result[name] = {'calls': int(match[1]), 'wall_seconds': float(match[2])}
    return result


def completed_prefix(report, orders):
    expected = [(pair, variant) for pair, order in enumerate(orders) for variant in order]
    actual = [(row['pair'], row['variant']) for row in report['rows']]
    if actual != expected[:len(actual)] or len(actual) >= len(expected):
        raise ValueError('Resume requires an incomplete ordered prefix')
    return set(actual)


def main(args):
    out = args.output.resolve()
    existing = None
    if args.resume:
        existing = json.loads((out / 'report.json').read_text())
        if existing.get('complete'): raise ValueError('Refusing to resume a completed run')
    else:
        out.mkdir(parents=True, exist_ok=False)
    inspection = inspect_cpus(cpu_set(args.cpu_candidates))
    inspection_path = out / (f'cpu-inspection-resume-{time.time_ns()}.json' if args.resume else 'cpu-inspection.json')
    with inspection_path.open('x') as target:
        target.write(json.dumps(inspection, indent=2) + '\n')
    print(json.dumps({'cpu_inspection': inspection['rows'][:6], 'quiet_core_observed': inspection['quiet_core_observed']}), flush=True)
    if args.inspect_only: return
    if not inspection['quiet_core_observed'] and not args.allow_shared_cpu:
        raise RuntimeError('No quiet core observed; explicit --allow-shared-cpu required for diagnostic-only timing')
    cpu = inspection['selected_cpu']
    prior_dir = args.prior.resolve(); build = prior_dir.parent
    prior = json.loads((prior_dir / 'report.json').read_text())
    screen_path = build.parent / 'pme-matched-extension-20260925/results/report.json'
    screen = json.loads(screen_path.read_text())
    if not prior.get('complete') or prior['selected_stock']['config'] != 'p4_288_rtol1e-06':
        raise ValueError('Unexpected prior benchmark')
    if sha(screen_path) != prior['screen_sha256'] or sha(build / 'validation/report.json') != prior['esp_validation_sha256']:
        raise ValueError('Accuracy authority changed')
    validation = json.loads((build / 'validation/report.json').read_text())
    for receipts in (prior['sha256'], screen['engine_sha256'], validation['sha256']):
        for path, expected in receipts.items():
            if sha(Path(path)) != expected: raise ValueError('Engine changed: ' + path)
    originals = {v: next(r for r in prior['pairs'] if r['variant'] == v) for v in ('stock', 'esp')}
    for row in originals.values():
        cmd = row['command']; tpr = Path(cmd[cmd.index('-s') + 1])
        if sha(tpr) != row['tpr_sha256']: raise ValueError('Timing input changed')
    orders = [['stock', 'esp'], ['esp', 'stock'], ['stock', 'esp'], ['esp', 'stock']]
    report = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Equal one-thread, one logical CPU and GPU replay; still cross-version, cross-SIMD and shared-host',
        'plan': {'orders': orders, 'steps': 5000, 'resetstep': 500, 'ntmpi': 1, 'ntomp': 1,
                 'cpu_affinity': [cpu], 'gpu': args.gpu, 'no_pilot_selection': True,
                 'inputs': {v: r['tpr_sha256'] for v, r in originals.items()}},
        'prior_report_sha256': sha(prior_dir / 'report.json'), 'prior_report': str(prior_dir / 'report.json'),
        'engine_sha256': dict(prior['sha256'], **screen['engine_sha256']),
        'accuracy_authority_sha256': {str(screen_path): sha(screen_path), str(build / 'validation/report.json'): sha(build / 'validation/report.json')},
        'script_sha256': sha(Path(__file__)), 'inspection': inspection, 'rows': [],
        'limitations': ['Affinity does not reserve the CPU or its SMT sibling',
                        'No exclusive CPU capacity; foreign work is neither stopped nor repinned',
                        'Stock 2026.3 AVX512 versus ESP author 2026.0 AVX2, not isolated algorithm attribution',
                        'Inherited three-frame engineering accuracy gate; not production trajectory validation',
                        'Scheduler samples cover the whole process, not only reset-step timing; Linux scheduler statistics may be disabled']}
    completed = set()
    if existing is not None:
        if existing['plan'] != report['plan'] or existing['engine_sha256'] != report['engine_sha256']:
            raise ValueError('Resume configuration changed')
        if existing['prior_report_sha256'] != report['prior_report_sha256']:
            raise ValueError('Prior authority changed on resume')
        completed = completed_prefix(existing, orders)
        old_source = Path(__file__).with_name('benchmark_fcrn_equal_threads.initial.py')
        if sha(old_source) != existing['script_sha256']:
            raise ValueError('Initial executed source not preserved')
        backup = out / 'report-before-resume.json'
        if sha(backup) != sha(out / 'report.json'):
            raise ValueError('Pre-resume report backup is not exact')
        for row in existing['rows']:
            folder = out / f"pair{row['pair']}-{row['variant']}"
            if sha(folder / 'run.log') != row['run_log_sha256']:
                raise ValueError('Completed run changed')
            samples = json.loads((folder / 'scheduler-samples.json').read_text())
            if len(samples) != row['affinity_samples'] or any(s['affinity'] != str(cpu) for s in samples):
                raise ValueError('Completed affinity record changed')
            row['script_sha256'] = existing['script_sha256']
        existing['resume'] = {'utc': datetime.now(timezone.utc).isoformat(),
                              'completed_runs': len(completed), 'inspection': inspection,
                              'previous_report_sha256': sha(backup), 'initial_script_sha256': sha(old_source)}
        existing['script_sha256'] = report['script_sha256']
        report = existing
    def save(): (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    idle(args.gpu); report['preflight'] = snapshot(args.gpu); save()
    for pair, order in enumerate(orders):
        for variant in order:
            if (pair, variant) in completed: continue
            idle(args.gpu)
            folder = out / f'pair{pair}-{variant}'; folder.mkdir()
            env = environment(build, folder, args.gpu) if variant == 'esp' else stock_env(args.gpu, 1)
            env = {k: v for k, v in env.items() if not k.startswith(('OMP_', 'KMP_', 'GOMP_'))}
            env.update(OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE', OMP_PROC_BIND='FALSE', MKL_NUM_THREADS='1')
            if variant == 'esp': env['SPIRAL_GPU_BENCHMARK_STEPS'] = '5000'
            command = replay_command(originals[variant]['command'], folder / 'run')
            gmx = command[0]
            loaded = run(['ldd', gmx], env, folder, 'ldd')
            expected = str(build / 'libgromacs.so.11') if variant == 'esp' else '/opt/gromacs-2026.3-cuda/lib/libgromacs.so'
            if expected not in loaded: raise ValueError('Wrong runtime resolution')
            run([gmx, '--version'], env, folder, 'version')
            command = ['taskset', '-c', str(cpu), *command]
            row = {'pair': pair, 'variant': variant, 'command': command,
                   'script_sha256': report['script_sha256'],
                   'tpr_sha256': originals[variant]['tpr_sha256'], 'before': snapshot(args.gpu),
                   'environment': {k: v for k, v in env.items() if k.startswith(('OMP_', 'SPIRAL_', 'GMX_', 'CUDA_', 'OPENBLAS_', 'MKL_')) or k == 'LD_LIBRARY_PATH'}}
            (folder / 'command.json').write_text(json.dumps(row, indent=2) + '\n')
            before = cpu_counters()
            wall, samples = timed_run(command, env, folder, cpu)
            busy = utilization(before, cpu_counters())
            log = (folder / 'run.log').read_text(); stdout = (folder / 'mdrun.log').read_text()
            if 'Finished mdrun' not in log or 'LINCS WARNING' in log + stdout:
                raise ValueError('Incomplete run or constraint warning')
            for needle in ('Using 1 OpenMP thread', 'PME tasks will do all aspects on the GPU', 'will update and constrain coordinates on the GPU'):
                if needle not in stdout: raise ValueError('Missing runtime requirement: ' + needle)
            row.update(performance(stdout), process_wall_seconds=wall, activity=timers(log), after=snapshot(args.gpu),
                       sampled_main_scheduler=samples[-1], affinity_samples=len(samples),
                       cpu_busy_percent={str(c): busy[c] for c in inspection['rows'][0]['siblings']})
            if variant == 'esp':
                receipt = json.loads((folder / 'native-5001.json').read_text())
                if (receipt['order'], receipt['mesh'], receipt['frame'], receipt['configured_step_limit']) != (6, [72]*3, 5001, 5000):
                    raise ValueError('Wrong ESP execution')
                if receipt['device_force_steps'] != 4950 or receipt['force_only_steps'] != 4950 or receipt['scalar_steps'] != 51:
                    raise ValueError('Unexpected ESP work counts')
                if 'SPIRAL native destroy: calls=5001 limit=5001 status=0' not in stdout:
                    raise ValueError('ESP destruction failed')
                row['native_receipt'] = receipt
            elif 'SPIRAL' in stdout + log:
                raise ValueError('Stock path contaminated')
            run([gmx, 'energy', '-f', folder / 'run.edr', '-o', folder / 'energy.xvg', '-dp'],
                env, folder, 'energy', 'Potential\nTotal-Energy\nTemperature\n\n')
            values = [[float(v) for v in line.split()] for line in (folder / 'energy.xvg').read_text().splitlines()
                      if line.strip() and not line.startswith(('#', '@'))]
            if len(values) != 51 or any(len(v) != 4 or not all(math.isfinite(x) for x in v) for v in values):
                raise ValueError('Invalid energy series')
            row['energy_first_last'] = [values[0], values[-1]]
            row['conserved_drift_kj_mol_ps_atom'] = float(re.search(r'Conserved energy drift:\s+(\S+)', log)[1])
            row['run_log_sha256'] = sha(folder / 'run.log')
            report['rows'].append(row); save()
            print(json.dumps({k: row[k] for k in ('pair', 'variant', 'ns_day', 'process_wall_seconds', 'sampled_main_scheduler')}), flush=True)
    medians = {v: statistics.median(r['ns_day'] for r in report['rows'] if r['variant'] == v) for v in originals}
    ratios = [next(r['ns_day'] for r in report['rows'] if r['pair'] == p and r['variant'] == 'esp') /
              next(r['ns_day'] for r in report['rows'] if r['pair'] == p and r['variant'] == 'stock') for p in range(len(orders))]
    report.update(complete=True, medians_ns_day=medians, paired_ratios=ratios,
                  median_paired_ratio=statistics.median(ratios), ratio_of_medians=medians['esp']/medians['stock'])
    save(); print(json.dumps({'medians_ns_day': medians, 'paired_ratios': ratios}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu-candidates', required=True)
    parser.add_argument('--inspect-only', action='store_true')
    parser.add_argument('--allow-shared-cpu', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Continue a verified partial run; requires preserved initial script and report backup')
    parser.add_argument('--gpu', type=int, default=0)
    main(parser.parse_args())
