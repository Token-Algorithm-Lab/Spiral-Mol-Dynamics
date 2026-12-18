"""Whole-step GPU benchmark after the shared three-frame accuracy gate."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import time

from validate_fcrn_native_p6 import BASE, environment, run
from validate_fcrn_esp_force_gate import sha
from screen_fcrn_stock_gpu_pme import STOCK, stock_env, idle, compile_helper, checked_variant, FRAMES
from repair_fcrn_chargeoff_gate import check, differences


def performance(text):
    perf = re.search(r'Performance:\s+([\d.]+)', text)
    timing = re.search(r'Time:\s+([\d.]+)\s+([\d.]+)', text)
    if not perf or not timing:
        raise ValueError('Missing timers')
    result = dict(ns_day=float(perf[1]), gromacs_core_seconds=float(timing[1]),
                  gromacs_wall_seconds=float(timing[2]))
    if not all(math.isfinite(v) and v > 0 for v in result.values()):
        raise ValueError('Invalid timers')
    return result


def snapshot(gpu):
    return {
        'utc': datetime.now(timezone.utc).isoformat(),
        'gpu': subprocess.check_output(['nvidia-smi', '-i', str(gpu),
            '--query-gpu=uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm,clocks.mem,power.draw',
            '--format=csv'], text=True),
        'uptime': subprocess.check_output(['uptime'], text=True),
        'cpu_processes': subprocess.check_output(['ps', '-eo', 'user,pid,pcpu,comm', '--sort=-pcpu'], text=True).splitlines()[:12]}


def main(args):
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    build = args.esp_build.resolve(); prior_build = args.prior_build.resolve()
    inputs = prior_build / 'inputs'; screen = args.screen.resolve()
    screened = json.loads((screen / 'report.json').read_text())
    validation = json.loads((build / 'validation/report.json').read_text())
    if not screened.get('complete') or not screened.get('eligible'):
        raise ValueError('No eligible stock configuration')
    if set(validation['frames']) != set(FRAMES) or not all(f['passed'] for f in validation['frames'].values()):
        raise ValueError('New ESP build must pass the same three-frame gate')
    if screened['input_manifest_sha256'] != sha(inputs / 'manifest.json') or validation['input_manifest_sha256'] != screened['input_manifest_sha256']:
        raise ValueError('Mismatched frozen reference inputs')
    report = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Same GPU, topology/state and engineering gates; stock 2026.3 versus ESP author 2026.0 implementation, not pure algorithm attribution',
        'plan': {'steps': 5000, 'resetstep': 500, 'pairs': 3, 'pilot_steps': 2000,
                 'pilot_resetstep': 200, 'stock_threads': [1, 4], 'esp_threads': 1,
                 'output_interval': 100, 'trajectory_output': 0, 'dt_ps': 0.002,
                 'coupling': 'no temperature/pressure coupling', 'nstlist': 20,
                 'pilot_selection': 'fastest tested eligible stock configuration and thread count',
                 'pair_order': [['stock', 'esp'], ['esp', 'stock'], ['stock', 'esp']]},
        'screen_sha256': sha(screen / 'report.json'), 'esp_validation_sha256': sha(build / 'validation/report.json'),
        'input_manifest_sha256': sha(inputs / 'manifest.json'), 'script_sha256': sha(Path(__file__)),
        'pilots': [], 'pairs': [], 'guards': {}, 'tprs': {},
        'limitations': ['three frozen frames do not certify long-trajectory or NPT accuracy',
                        'shared CPU host; no background processes stopped',
                        'ESP retains per-step diagnostic synchronization',
                        'not an exhaustive PME parameter search; cross-version engine comparison']}
    def save(): (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    report['preflight'] = snapshot(args.gpu); idle(args.gpu); save()
    helper, helper_env = compile_helper(build, out)
    configs = {}
    for name in screened['eligible']:
        case = screened['cases'][name]
        target = out / (name + '.tpr')
        report['tprs'][name] = checked_variant(helper, helper_env, inputs / 'charged.tpr', target,
                                               'timing', 4, case['mesh'], case['rtol'])
        configs[name] = target
        # Timing changes only I/O relative to the actual screened TPR.
        check([BASE / 'build/bin/gmx', 'check', '-s1', screen / name / 'charged.tpr', '-s2', target,
               '-tol', '0', '-abstol', '0'], helper_env, out, name + '-screen-to-timing')
        diff = differences(out / (name + '-screen-to-timing.txt'))
        if any(not line.startswith(('inputrec->nstfout', 'inputrec->nstenergy',
                                    'inputrec->nstcalcenergy', 'inputrec->nstlog')) for line in diff):
            raise ValueError('Screen and timing input differ physically')
    esp_tpr = out / 'esp-p6-72.tpr'
    report['tprs']['esp'] = checked_variant(helper, helper_env, inputs / 'charged.tpr', esp_tpr,
                                           'timing', 6, 72, 1e-5)
    save()

    def md(label, variant, tpr, threads, steps, reset=None, reject=None, optin=True):
        idle(args.gpu)
        folder = out / label; folder.mkdir()
        if variant == 'esp':
            gmx = BASE / 'build/bin/gmx'; env = environment(build, folder, args.gpu)
            if optin: env['SPIRAL_GPU_BENCHMARK_STEPS'] = '5000'
        else:
            gmx = STOCK; env = stock_env(args.gpu, threads)
        loaded = run(['ldd', gmx], env, folder, 'ldd')
        expected = str(build / 'libgromacs.so.11') if variant == 'esp' else '/opt/gromacs-2026.3-cuda/lib/libgromacs.so'
        if expected not in loaded: raise ValueError('Wrong benchmark runtime')
        command = [gmx, 'mdrun', '-s', tpr, '-deffnm', folder / 'run', '-nsteps', str(steps),
                   '-ntmpi', '1', '-ntomp', str(threads), '-nb', 'gpu', '-pme', 'gpu',
                   '-bonded', 'gpu', '-update', 'gpu', '-pin', 'off', '-notunepme', '-nstlist', '20']
        if reset is not None: command += ['-resetstep', str(reset)]
        record = {'label': label, 'variant': variant, 'threads': threads, 'tpr_sha256': sha(tpr),
                  'command': list(map(str, command)), 'before': snapshot(args.gpu),
                  'environment': {k: v for k, v in env.items() if k.startswith(('GMX_', 'SPIRAL_', 'CUDA_', 'OMP_', 'OPENBLAS_')) or k == 'LD_LIBRARY_PATH'}}
        (folder / 'command.json').write_text(json.dumps(record, indent=2) + '\n')
        started = time.monotonic()
        output = run(command, env, folder, 'mdrun', expected_failure=reject)
        record['process_wall_seconds'] = time.monotonic() - started
        record['after'] = snapshot(args.gpu)
        if reject:
            report['guards'][label] = True; save(); return record
        log = (folder / 'run.log').read_text()
        if 'Finished mdrun' not in log or 'LINCS WARNING' in output + log:
            raise RuntimeError('Incomplete run or LINCS warning')
        for needle in ('PME tasks will do all aspects on the GPU', 'will update and constrain coordinates on the GPU'):
            if needle not in output + log: raise ValueError('Missing GPU path: ' + needle)
        record.update(performance(output), run_log_sha256=sha(folder / 'run.log'))
        if variant == 'esp':
            receipt = json.loads((folder / f'native-{steps + 1}.json').read_text())
            if receipt['configured_step_limit'] != 5000 or receipt['frame'] != steps + 1 or receipt['mesh'] != [72] * 3 or receipt['order'] != 6:
                raise ValueError('Wrong resident path or incomplete steps')
            if receipt['force_only_steps'] < steps * .9 or receipt['device_force_steps'] < steps * .9:
                raise ValueError('Resident force-only path not exercised')
            if f'SPIRAL native destroy: calls={steps+1} limit={steps+1} status=0' not in output:
                raise ValueError('Unclosed ESP lifecycle')
            record['native_receipt'] = receipt
        elif 'SPIRAL' in output + log:
            raise ValueError('Not a stock run')
        run([gmx, 'energy', '-f', folder / 'run.edr', '-o', folder / 'energy.xvg', '-dp'],
            env, folder, 'energy', 'Potential\nTotal-Energy\nTemperature\n\n')
        rows = [[float(v) for v in line.split()] for line in (folder / 'energy.xvg').read_text().splitlines()
                if line.strip() and not line.startswith(('#', '@'))]
        if not rows or any(len(r) != 4 or not all(math.isfinite(v) for v in r) for r in rows):
            raise ValueError('Invalid energy series')
        record['energy_trace'] = {'frames': len(rows), 'first': rows[0], 'last': rows[-1],
                                  'columns': ['time_ps', 'potential_kj_mol', 'total_energy_kj_mol', 'temperature_K']}
        print(json.dumps({k: record[k] for k in ('label', 'variant', 'threads', 'ns_day', 'process_wall_seconds')}), flush=True)
        return record

    md('reject-default-201', 'esp', esp_tpr, 1, 201, reject='Unsupported bounded native ESP configuration', optin=False)
    md('reject-optin-5001', 'esp', esp_tpr, 1, 5001, reject='Unsupported bounded native ESP configuration')
    for name, tpr in configs.items():
        for threads in (1, 4):
            row = md(f'pilot-{name}-t{threads}', 'stock', tpr, threads, 2000, 200)
            row['config'] = name; report['pilots'].append(row); save()
    best = max(report['pilots'], key=lambda r: r['ns_day'])
    report['selected_stock'] = {k: best[k] for k in ('config', 'threads', 'ns_day')}; save()
    for pair, order in enumerate(report['plan']['pair_order']):
        for variant in order:
            row = md(f'pair{pair}-{variant}', variant,
                     esp_tpr if variant == 'esp' else configs[best['config']],
                     1 if variant == 'esp' else best['threads'], 5000, 500)
            row['pair'] = pair; report['pairs'].append(row); save()
    medians = {v: statistics.median(r['ns_day'] for r in report['pairs'] if r['variant'] == v) for v in ('stock', 'esp')}
    ratios = [next(r['ns_day'] for r in report['pairs'] if r['pair'] == p and r['variant'] == 'esp') /
              next(r['ns_day'] for r in report['pairs'] if r['pair'] == p and r['variant'] == 'stock') for p in range(3)]
    report['medians_ns_day'] = medians
    report['paired_esp_stock_ratios'] = ratios
    report['median_ratio'] = statistics.median(ratios)
    report['sha256'] = {str(p): sha(p) for p in (BASE / 'build/bin/gmx', STOCK, build / 'libgromacs.so.11',
                                               build / 'libspiralesp.so', build / 'libmuparser.so.2')}
    report['complete'] = True; save()
    print(json.dumps({'medians_ns_day': medians, 'paired_ratios': ratios}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('esp-build', 'prior-build', 'screen', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    main(parser.parse_args())
