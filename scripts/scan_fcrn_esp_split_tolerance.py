"""Test whether ESP/PME force mismatch responds to ESP splitting tolerance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from scan_fcrn_esp_accuracy import forces, metrics, parse_mdp, write_mdp, electrostatic


TOLERANCES = (1e-3, 1e-4, 1e-5, 1e-6)
GRID = 96
ORDER = 6


def call(command, env, log, input_text=None):
    with log.open('w') as stream:
        subprocess.run([str(item) for item in command], env=env, input=input_text,
                       text=True, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=1800)


def main(args):
    source = args.source.resolve()
    scan = args.scan.resolve()
    reference_dir = args.reference.resolve()
    output = args.output.resolve()
    neutral_top = scan / 'esp-neutral.top'
    if not neutral_top.is_file():
        raise FileNotFoundError(f'Corrected neutral topology missing: {neutral_top}')
    ref = electrostatic(
        forces(reference_dir / 'charged-forces.xvg'),
        forces(reference_dir / 'neutral-forces.xvg'))
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS='1', GMX_MAXBACKUP='-1',
               LD_LIBRARY_PATH=str(args.esp_libs) + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
               GMXLIB=str(args.esp_top))
    base = parse_mdp(source / 'nvt_50k.mdp')
    results = {}
    pattern = re.compile(r'Using a fourier grid of (\d+)x(\d+)x(\d+)')
    for tolerance in TOLERANCES:
        label = f'{tolerance:.0e}'.replace('+', '')
        folder = output / f'rtol-{label}'
        folder.mkdir()
        states = {}
        for state, topology in (('charged', source / 'topol.top'),
                                ('neutral', neutral_top)):
            mdp = folder / f'{state}.mdp'
            write_mdp(mdp, base, ORDER, 0.12, tolerance)
            with mdp.open('a') as stream:
                stream.write(f'fourier-nx = {GRID}\nfourier-ny = {GRID}\nfourier-nz = {GRID}\n')
            tpr = folder / f'{state}.tpr'
            command = [args.gmx, 'grompp', '-f', mdp, '-c', source / 'em.gro',
                       '-p', topology, '-o', tpr, '-po', folder / f'{state}-resolved.mdp']
            command += ['-pp', folder / 'expanded.top'] if state == 'charged' else ['-maxwarn', '1']
            call(command, env, folder / f'{state}-grompp.log')
            log = (folder / f'{state}-grompp.log').read_text()
            if state == 'neutral':
                if 'System has non-zero total charge' in log:
                    raise RuntimeError(f'Neutral topology has net charge at rtol={tolerance}')
                if (log.count('WARNING ') != 1 or 'system without' not in log.lower()
                        or 'charges.' not in log):
                    raise RuntimeError(f'Unexpected neutral warning at rtol={tolerance}')
            match = pattern.search(log)
            if match is None or tuple(map(int, match.groups())) != (GRID, GRID, GRID):
                raise RuntimeError(f'ESP grid changed at rtol={tolerance}')
            prefix = folder / state
            call([args.gmx, 'mdrun', '-s', tpr, '-deffnm', prefix, '-rerun',
                  source / 'em.gro', '-ntmpi', '1', '-ntomp', str(args.threads),
                  '-nb', 'cpu', '-pme', 'cpu', '-bonded', 'cpu', '-update', 'cpu',
                  '-pin', 'off', '-notunepme'], env, folder / f'{state}-mdrun.log')
            force_path = folder / f'{state}-forces.xvg'
            call([args.gmx, 'traj', '-s', tpr, '-f', prefix.with_suffix('.trr'),
                  '-of', force_path, '-fp'], env, folder / f'{state}-traj.log', 'System\n')
            states[state] = forces(force_path)
        vector = electrostatic(states['charged'], states['neutral'])
        results[label] = {
            'ewald_rtol': tolerance,
            'grid': [GRID, GRID, GRID],
            'relative_l2_to_corrected_pme_p8_560': metrics(vector, ref)['relative_l2'],
            'absolute_force_metrics_vs_corrected_pme_p8_560': metrics(vector, ref),
            'charged_tpr_sha256': hashlib.sha256((folder / 'charged.tpr').read_bytes()).hexdigest(),
        }
        print(f'COMPLETE rtol={tolerance:g}', flush=True)
    report = {
        'scope': 'single FcRn frame; ESP order 6, fixed 96^3 grid; vary ESP ewald-rtol only',
        'reference': 'corrected PME order 8, explicit 560^3 grid; comparison reference, not certified exact',
        'results': results,
        'performance_measured': False,
        'source_sha256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                          for name in ('nvt_50k.mdp', 'em.gro', 'topol.top')},
        'limitations': ['one coordinate frame', 'cross-engine parameter semantics differ',
                        'does not prove equal accuracy or a performance advantage'],
    }
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scan', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gmx', type=Path, required=True)
    parser.add_argument('--esp-libs', type=Path, required=True)
    parser.add_argument('--esp-top', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    main(parser.parse_args())
