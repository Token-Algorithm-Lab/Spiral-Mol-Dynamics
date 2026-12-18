"""Audit existing FcRn PME references by switching only the short-range kernel.

Run on the eight-V100 host. Original TPRs and snapshots are reused, not rebuilt.
The table path is a cross-check, not a declaration of exact physical truth.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess

from scan_fcrn_esp_accuracy import forces, metrics, parse_mdp, electrostatic


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, env, cwd, log, stdin=None):
    with log.open('w') as stream:
        subprocess.run([str(v) for v in command], env=env, cwd=cwd, input=stdin,
                       text=True, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=600)


def main(args):
    home = args.root.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    scan = home / 'esp-equal-error-screen-20260924-fixed-v2'
    refined = home / 'esp-pme-reference-refine-20260924-corrected-v2'
    trace = home / 'fcrn-stock-pme-trace-20260925-v2'
    source = home / 'Spiral-Mol-Dynamics-smoke/artifacts/fcrn_gromacs/native_6c97_ab_gmx'
    gro = source / 'em.gro'
    if sha(gro) != 'c2d5eff7963369d0822dff8cf622faf9f59039c747ea148d72af4f9cab16871d':
        raise RuntimeError('Frozen coordinate identity changed')
    gmx = home / 'opt/gromacs-2026.3-cuda/bin/gmx'
    libs = home / 'opt/gromacs-2026.3-cuda/lib'
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('GMX_', 'SPIRAL_'))}
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1',
               LD_LIBRARY_PATH=str(libs) + ':' + str(home / 'envs/gromacs-2026-cuda/lib'),
               GMX_MAXBACKUP='-1')
    run([gmx, '--version'], env, out, out / 'gmx-version.txt')
    run(['ldd', gmx], env, out, out / 'ldd.txt')
    dependencies = {}
    for line in (out / 'ldd.txt').read_text().splitlines():
        if '=>' in line:
            name, target = line.split('=>', 1)
            path = Path(target.strip().split()[0])
            if path.is_file():
                dependencies[name.strip()] = {'path': str(path.resolve()), 'sha256': sha(path)}
    loaded = dependencies.get('libgromacs.so.11', {})
    if loaded.get('path') != str((libs / 'libgromacs.so.11').resolve()):
        raise RuntimeError('Unexpected GROMACS library resolution')
    archived = out / 'source'
    archived.mkdir()
    for rel in ('simd/include/gromacs/simd/simd_math.h', 'nbnxm/nbnxm_setup.cpp'):
        path = home / 'src/gromacs-2026.3/src/gromacs' / rel
        shutil.copy2(path, archived / path.name)

    cases = {
        'p6_96_rtol5': (trace, '{state}/input.tpr', '{state}/resolved.mdp', '{state}/total-forces.xvg'),
        'p6_192_rtol10': (scan / 'pme_ref_p6_h006', '{state}.tpr', '{state}-resolved.mdp', '{state}-forces.xvg'),
        'p8_280_rtol12': (scan / 'pme_ref_p8_h004', '{state}.tpr', '{state}-resolved.mdp', '{state}-forces.xvg'),
        'p8_560_rtol12': (refined / 'pme_ref_p8_h002', '{state}.tpr', '{state}-resolved.mdp', '{state}-forces.xvg'),
    }
    vectors, historical, records = {}, {}, {}
    for name, (folder, tpr_pattern, mdp_pattern, force_pattern) in cases.items():
        historical[name] = electrostatic(forces(folder / force_pattern.format(state='charged')),
                                         forces(folder / force_pattern.format(state='neutral')))
        records[name] = {'inputs': {}, 'modes': {}}
        for state in ('charged', 'neutral'):
            tpr = folder / tpr_pattern.format(state=state)
            mdp = folder / mdp_pattern.format(state=state)
            records[name]['inputs'][state] = {
                'tpr': str(tpr), 'tpr_sha256': sha(tpr), 'resolved_mdp_sha256': sha(mdp),
                'resolved_parameters': parse_mdp(mdp),
                'historical_force_sha256': sha(folder / force_pattern.format(state=state)),
            }
        for mode in ('analytical', 'table'):
            work = out / name / mode
            work.mkdir(parents=True)
            run_env = dict(env)
            run_env['GMX_NBNXN_EWALD_' + mode.upper()] = '1'
            states = {}
            mode_record = {'environment_override': {'GMX_NBNXN_EWALD_' + mode.upper(): '1'},
                           'states': {}}
            for state in ('charged', 'neutral'):
                tpr = folder / tpr_pattern.format(state=state)
                prefix = work / state
                command = [gmx, 'mdrun', '-s', tpr, '-rerun', gro, '-deffnm', prefix,
                           '-ntmpi', '1', '-ntomp', '8', '-nb', 'cpu', '-pme', 'cpu',
                           '-bonded', 'cpu', '-update', 'cpu', '-pin', 'off', '-notunepme']
                run(command, run_env, work, work / f'{state}-mdrun.txt')
                log = prefix.with_suffix('.log').read_text()
                width = re.search(r'Gaussian width \(1/beta\) of ([\d.eE+-]+)', log)
                if not width:
                    raise RuntimeError('PME did not report Gaussian width')
                beta = 1.0 / float(width.group(1))
                rc = float(records[name]['inputs'][state]['resolved_parameters']['rcoulomb'])
                force_file = work / f'{state}-forces.xvg'
                run([gmx, 'traj', '-s', tpr, '-f', prefix.with_suffix('.trr'),
                     '-of', force_file, '-fp'], run_env, work, work / f'{state}-traj.txt', 'System\n')
                states[state] = forces(force_file)
                mode_record['states'][state] = {
                    'command': [str(v) for v in command], 'beta_rc_from_rounded_log': beta * rc,
                    'force_sha256': sha(force_file),
                    'kernel_log': [line.strip() for line in log.splitlines()
                                   if 'kernels' in line or 'NxN' in line or 'Gaussian width' in line],
                }
            vectors[name, mode] = electrostatic(states['charged'], states['neutral'])
            mode_record['replay_difference_vs_historical'] = metrics(vectors[name, mode], historical[name])
            records[name]['modes'][mode] = mode_record
            print(f'COMPLETE {name} {mode} replay_relative_l2='
                  f'{mode_record["replay_difference_vs_historical"]["relative_l2"]:.8g}', flush=True)
        records[name]['analytical_vs_table'] = metrics(vectors[name, 'analytical'], vectors[name, 'table'])

    reference = vectors['p8_560_rtol12', 'table']
    candidates = {}
    for name in ('esp_p4_h012', 'esp_p6_h012', 'esp_p6_h015', 'esp_p6_h018', 'esp_p6_h021'):
        folder = scan / name
        vector = electrostatic(forces(folder / 'charged-forces.xvg'), forces(folder / 'neutral-forces.xvg'))
        candidates[name] = {
            'vs_old_analytical_p8_560': metrics(vector, historical['p8_560_rtol12']),
            'vs_table_p8_560': metrics(vector, reference),
            'force_sha256': {state: sha(folder / f'{state}-forces.xvg') for state in ('charged', 'neutral')},
        }
    report = {
        'scope': 'fixed TPR and FcRn frame; stock GROMACS 2026.3 CPU analytical/table short-range kernel audit',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'hostname': socket.gethostname(),
        'coordinate_sha256': sha(gro), 'binary_sha256': sha(gmx), 'loaded_dependencies': dependencies,
        'environment': {k: env[k] for k in ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'LD_LIBRARY_PATH')},
        'script_sha256': sha(Path(__file__)), 'helper_sha256': sha(Path(__file__).with_name('scan_fcrn_esp_accuracy.py')),
        'records': records,
        'all_pme_vs_table_p8_560': {f'{name}/{mode}': metrics(vector, reference)
                                    for (name, mode), vector in vectors.items()},
        'esp_candidates': candidates,
        'limitations': ['single frame', 'single-precision engine; table path is not a certified exact reference',
                        'historical runs lacked ldd receipts; analytical replay is the reproducibility check',
                        'historical ESP candidates are not rerun here', 'no performance inference'],
    }
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'pme': report['all_pme_vs_table_p8_560'], 'esp': candidates}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/home/ubuntu'))
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
