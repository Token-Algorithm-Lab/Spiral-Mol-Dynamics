"""Audit FcRn PME grid convergence with explicit Fourier meshes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from scan_fcrn_esp_accuracy import forces, metrics, parse_mdp, write_mdp, electrostatic


GRIDS = (320, 360, 384, 400, 432, 448, 480, 512, 560)


def call(command, env, log, input_text=None):
    with log.open('w') as stream:
        subprocess.run([str(item) for item in command], env=env, input=input_text,
                       text=True, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=1800)


def main(args):
    grids = tuple(args.grids) if args.grids else GRIDS
    if len(grids) < 2 or tuple(sorted(set(grids))) != grids:
        raise ValueError('Provide at least two unique, increasing grid sizes')
    source = args.source.resolve()
    scan = args.scan.resolve()
    output = args.output.resolve()
    neutral_top = scan / 'pme-neutral.top'
    if not neutral_top.is_file():
        raise FileNotFoundError(f'Corrected neutral topology missing: {neutral_top}')
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS='1', GMX_MAXBACKUP='-1',
               LD_LIBRARY_PATH=str(args.pme_libs) + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
               GMXLIB=str(args.pme_top))
    base = parse_mdp(source / 'nvt_50k.mdp')
    vectors = {}
    records = {}
    pattern = re.compile(r'Using a fourier grid of (\d+)x(\d+)x(\d+)')
    for grid in grids:
        name = f'pme_p8_grid{grid}'
        folder = output / name
        folder.mkdir()
        states = {}
        for state, topology in (('charged', source / 'topol.top'),
                                ('neutral', neutral_top)):
            mdp = folder / f'{state}.mdp'
            write_mdp(mdp, base, 8, 0.02, 1e-12)
            with mdp.open('a') as stream:
                stream.write(f'fourier-nx = {grid}\n')
                stream.write(f'fourier-ny = {grid}\n')
                stream.write(f'fourier-nz = {grid}\n')
            tpr = folder / f'{state}.tpr'
            command = [args.gmx, 'grompp', '-f', mdp, '-c', source / 'em.gro',
                       '-p', topology, '-o', tpr, '-po', folder / f'{state}-resolved.mdp']
            if state == 'neutral':
                command += ['-maxwarn', '1']
            else:
                command += ['-pp', folder / 'expanded.top']
            call(command, env, folder / f'{state}-grompp.log')
            log = (folder / f'{state}-grompp.log').read_text()
            if state == 'neutral':
                if 'System has non-zero total charge' in log:
                    raise RuntimeError(f'Neutral topology has net charge at grid {grid}')
                if (log.count('WARNING ') != 1 or 'system without' not in log.lower()
                        or 'charges.' not in log):
                    raise RuntimeError(f'Unexpected neutral PME warning at grid {grid}')
            match = pattern.search(log)
            if match is None:
                raise RuntimeError(f'GROMACS did not report a PME grid at {grid}')
            actual_grid = tuple(int(value) for value in match.groups())
            if actual_grid != (grid, grid, grid):
                raise RuntimeError(f'Requested grid {grid}, got {actual_grid}')
            prefix = folder / state
            call([args.gmx, 'mdrun', '-s', tpr, '-deffnm', prefix, '-rerun',
                  source / 'em.gro', '-ntmpi', '1', '-ntomp', str(args.threads),
                  '-nb', 'cpu', '-pme', 'cpu', '-bonded', 'cpu', '-update', 'cpu',
                  '-pin', 'off', '-notunepme'], env, folder / f'{state}-mdrun.log')
            force_file = folder / f'{state}-forces.xvg'
            call([args.gmx, 'traj', '-s', tpr, '-f', prefix.with_suffix('.trr'),
                  '-of', force_file, '-fp'], env, folder / f'{state}-traj.log', 'System\n')
            states[state] = forces(force_file)
        vectors[grid] = electrostatic(states['charged'], states['neutral'])
        records[grid] = {
            'grid': [grid, grid, grid],
            'charged_tpr_sha256': hashlib.sha256((folder / 'charged.tpr').read_bytes()).hexdigest(),
            'neutral_tpr_sha256': hashlib.sha256((folder / 'neutral.tpr').read_bytes()).hexdigest(),
            'charged_resolved_mdp_sha256': hashlib.sha256(
                (folder / 'charged-resolved.mdp').read_bytes()).hexdigest(),
            'neutral_resolved_mdp_sha256': hashlib.sha256(
                (folder / 'neutral-resolved.mdp').read_bytes()).hexdigest(),
        }
        print(f'COMPLETE grid={grid}', flush=True)

    finest = vectors[max(grids)]
    errors = {grid: metrics(vectors[grid], finest)['relative_l2'] for grid in grids}
    adjacent = {f'{left}->{right}': metrics(vectors[left], vectors[right])['relative_l2']
                for left, right in zip(grids, grids[1:])}
    report = {
        'scope': 'one fixed FcRn frame; CPU PME order 8, ewald-rtol 1e-12; explicit cubic Fourier meshes',
        'tested_grids': list(grids),
        'reference_grid': max(grids),
        'relative_force_l2_vs_finest_grid': errors,
        'adjacent_grid_relative_force_l2': adjacent,
        'records': records,
        'source_sha256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                          for name in ('nvt_50k.mdp', 'em.gro', 'topol.top')},
        'performance_measured': False,
        'limitations': ['single frame', 'finest grid is not an analytic reference',
                        'charged-minus-neutral force subtraction',
                        'must not infer convergence from one pair of grids'],
    }
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scan', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gmx', type=Path, required=True)
    parser.add_argument('--pme-libs', type=Path, required=True)
    parser.add_argument('--pme-top', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--grids', type=int, nargs='+', default=None)
    main(parser.parse_args())
