"""Refine the CPU PME force reference after a fixed-frame convergence warning."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

from scan_fcrn_esp_accuracy import forces, metrics, parse_mdp, write_mdp, electrostatic


CASES = [('pme_ref_p8_h003', 8, 0.03), ('pme_ref_p8_h0025', 8, 0.025),
         ('pme_ref_p8_h002', 8, 0.02)]


def call(args, env, log, input_text=None):
    with log.open('w') as output:
        subprocess.run([str(arg) for arg in args], env=env, input=input_text, text=True,
                       stdout=output, stderr=subprocess.STDOUT, check=True, timeout=1800)


def read_electrostatic(folder):
    return electrostatic(forces(folder / 'charged-forces.xvg'),
                         forces(folder / 'neutral-forces.xvg'))


def main(args):
    root = args.scan.resolve()
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = parse_mdp(source / 'nvt_50k.mdp')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS='1', GMX_MAXBACKUP='-1',
               LD_LIBRARY_PATH=str(args.pme_libs) + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
               GMXLIB=str(args.pme_top))
    results = {}
    for name, order, spacing in CASES:
        case = output / name
        case.mkdir()
        for state, topology in (('charged', source / 'topol.top'),
                                ('neutral', root / 'pme-neutral.top')):
            mdp = case / f'{state}.mdp'
            write_mdp(mdp, base, order, spacing, 1e-12)
            tpr = case / f'{state}.tpr'
            command = [args.pme_gmx, 'grompp', '-f', mdp, '-c', source / 'em.gro',
                       '-p', topology, '-o', tpr, '-po', case / f'{state}-resolved.mdp']
            if state == 'neutral':
                command += ['-maxwarn', '1']
            call(command, env, case / f'{state}-grompp.log')
            if state == 'neutral':
                neutral_log = (case / 'neutral-grompp.log').read_text()
                if (neutral_log.count('WARNING ') != 1 or
                        'System has non-zero total charge' in neutral_log or
                        'system without' not in neutral_log.lower() or
                        'charges.' not in neutral_log):
                    raise RuntimeError('Neutral PME grompp emitted an unexpected warning')
            prefix = case / state
            call([args.pme_gmx, 'mdrun', '-s', tpr, '-deffnm', prefix, '-rerun',
                  source / 'em.gro', '-ntmpi', '1', '-ntomp', str(args.threads),
                  '-nb', 'cpu', '-pme', 'cpu', '-bonded', 'cpu', '-update', 'cpu',
                  '-pin', 'off', '-notunepme'], env, case / f'{state}-mdrun.log')
            force_file = case / f'{state}-forces.xvg'
            call([args.pme_gmx, 'traj', '-s', tpr, '-f', prefix.with_suffix('.trr'),
                  '-of', force_file, '-fp'], env, case / f'{state}-traj.log', 'System\n')
        log = (case / 'charged-grompp.log').read_text()
        results[name] = {
            'order': order, 'fourierspacing_nm': spacing,
            'grid_log': next(line.strip() for line in log.splitlines()
                             if 'Using a fourier grid of' in line),
        }
        print(f'COMPLETE {name} {results[name]["grid_log"]}', flush=True)

    all_vectors = {
        name: read_electrostatic(root / name)
        for name in ('esp_p4_h012', 'esp_p6_h012', 'esp_p6_h015', 'esp_p6_h018',
                     'esp_p6_h021', 'pme_ref_p6_h006', 'pme_ref_p8_h004')
    }
    all_vectors.update({name: read_electrostatic(output / name) for name, _, _ in CASES})
    finest = all_vectors['pme_ref_p8_h002']
    esp_errors = {name: metrics(all_vectors[name], finest)
                  for name in ('esp_p4_h012', 'esp_p6_h012', 'esp_p6_h015',
                               'esp_p6_h018', 'esp_p6_h021')}
    convergence = {
        name: metrics(all_vectors[name], finest)['relative_l2']
        for name in ('pme_ref_p6_h006', 'pme_ref_p8_h004', 'pme_ref_p8_h003',
                     'pme_ref_p8_h0025')
    }
    converged = convergence['pme_ref_p8_h0025'] <= 1e-5
    eligible = [name for name, value in esp_errors.items()
                if value['relative_l2'] <= 1e-4] if converged else []
    report = {
        'scope': 'one frozen FcRn coordinate frame; PME reference convergence refinement',
        'reference_candidate': 'PME order 8, spacing 0.020 nm, ewald-rtol 1e-12',
        'pme_force_refinement_relative_l2_to_0.020nm': convergence,
        'reference_converged_to_1e-5': converged,
        'esp_electrostatic_errors_vs_0.020nm_reference': esp_errors,
        'smallest_mesh_candidate_meeting_1e-4_gate': min(
            eligible, key=lambda key: math.prod(
                json.loads((root / 'report.json').read_text())['cases'][key]['grid']))
            if eligible else None,
        'performance_measured': False,
        'limitations': ['single coordinate only', 'fixed rcoulomb=1.0 nm',
                        'accuracy candidate ranking is withheld unless PME refinement is <=1e-5'],
    }
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scan', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pme-gmx', type=Path, required=True)
    parser.add_argument('--pme-libs', type=Path, required=True)
    parser.add_argument('--pme-top', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    main(parser.parse_args())
