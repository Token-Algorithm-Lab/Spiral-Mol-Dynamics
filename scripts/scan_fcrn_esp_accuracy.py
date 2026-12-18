"""Fixed-coordinate ESP/PME electrostatic accuracy screen for an FcRn snapshot."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess


ESP_CASES = [
    ('esp_p4_h012', 4, 0.12, 1e-5),
    ('esp_p6_h012', 6, 0.12, 1e-5),
    ('esp_p6_h015', 6, 0.15, 1e-5),
    ('esp_p6_h018', 6, 0.18, 1e-5),
    ('esp_p6_h021', 6, 0.21, 1e-5),
]
PME_CASES = [
    ('pme_ref_p6_h006', 6, 0.06, 1e-10),
    ('pme_ref_p8_h004', 8, 0.04, 1e-12),
]
ACCURACY_LIMIT = 1e-4


def call(args, env, log, input_text=None):
    with log.open('w') as output:
        subprocess.run([str(arg) for arg in args], env=env, input=input_text, text=True,
                       stdout=output, stderr=subprocess.STDOUT, check=True, timeout=900)


def parse_mdp(path):
    settings = {}
    for line in path.read_text().splitlines():
        clean = line.split(';', 1)[0].strip()
        if '=' in clean:
            key, value = clean.split('=', 1)
            settings[key.strip()] = value.strip()
    return settings


def write_mdp(path, base, order, spacing, tolerance):
    settings = dict(base)
    settings.update({
        'integrator': 'md', 'nsteps': '1', 'gen_vel': 'yes', 'gen_seed': '260922',
        'nstxout': '0', 'nstvout': '0', 'nstfout': '1',
        'nstxout-compressed': '0', 'nstenergy': '1', 'nstlog': '1',
        'nstcalcenergy': '1', 'pme_order': str(order),
        'fourierspacing': f'{spacing:g}', 'ewald-rtol': f'{tolerance:g}',
        'tcoupl': 'no', 'pcoupl': 'no',
    })
    path.write_text(''.join(f'{key} = {value}\n' for key, value in settings.items()))


def neutralize_topology(source, destination):
    section = None
    changed = 0
    output = []
    for line in source.read_text().splitlines():
        body, separator, comment = line.partition(';')
        stripped = body.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            section = stripped.strip('[] ').lower()
        elif section == 'atoms' and stripped:
            fields = stripped.split()
            if fields[0].isdigit() and len(fields) >= 7:
                fields[6] = '0.0'
                if len(fields) >= 10:
                    fields[9] = '0.0'
                body = ' '.join(fields)
                changed += 1
        output.append(body + (separator + comment if separator else ''))
    if changed < 1000:
        raise ValueError(f'Only neutralized {changed} atom definitions in {source}')
    destination.write_text('\n'.join(output) + '\n')
    return changed


def forces(path):
    rows = [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith(('#', '@'))]
    if len(rows) != 1:
        raise ValueError(f'Expected one force frame in {path}, found {len(rows)}')
    values = [float(value) for value in rows[0][1:]]
    if len(values) != 116766 * 3 or not all(math.isfinite(value) for value in values):
        raise ValueError(f'Invalid FcRn force vector in {path}')
    return values


def electrostatic(charged, neutral):
    return [a - b for a, b in zip(charged, neutral)]


def metrics(candidate, reference):
    delta = [a - b for a, b in zip(candidate, reference)]
    sum_sq = sum(value * value for value in delta)
    atom_norms = [math.sqrt(sum(delta[i + axis] ** 2 for axis in range(3)))
                  for i in range(0, len(delta), 3)]
    ordered = sorted(atom_norms)
    return {
        'relative_l2': math.sqrt(sum_sq / sum(value * value for value in reference)),
        'rms_component_kj_mol_nm': math.sqrt(sum_sq / len(delta)),
        'max_atom_norm_kj_mol_nm': ordered[-1],
        'p99_atom_norm_kj_mol_nm': ordered[int(0.99 * (len(ordered) - 1))],
    }


def main(args):
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base_mdp = parse_mdp(source / 'nvt_50k.mdp')
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS='1', GMX_MAXBACKUP='-1')
    esp_env = dict(env, LD_LIBRARY_PATH=str(args.esp_libs) + ':' + env.get('LD_LIBRARY_PATH', ''),
                   GMXLIB=str(args.esp_top))
    pme_env = dict(env, LD_LIBRARY_PATH=str(args.pme_libs) + ':' + env.get('LD_LIBRARY_PATH', ''),
                   GMXLIB=str(args.pme_top))
    engines = {'esp': (args.esp_gmx, esp_env), 'pme': (args.pme_gmx, pme_env)}

    neutral_tops = {}
    neutralized = {}
    for engine, (gmx, run_env) in engines.items():
        prefix = output / f'{engine}-topology'
        probe_mdp = output / f'{engine}-topology.mdp'
        write_mdp(probe_mdp, base_mdp, 4, 0.12, 1e-5)
        call([gmx, 'grompp', '-f', probe_mdp, '-c', source / 'em.gro', '-p',
              source / 'topol.top', '-o', prefix.with_suffix('.tpr'), '-po',
              output / f'{engine}-resolved.mdp', '-pp', output / f'{engine}-expanded.top'],
             run_env, output / f'{engine}-topology-grompp.log')
        neutral_tops[engine] = output / f'{engine}-neutral.top'
        neutralized[engine] = neutralize_topology(output / f'{engine}-expanded.top',
                                                   neutral_tops[engine])

    results = {}
    candidate_vectors = {}
    grid_pattern = re.compile(r'fourier grid of (\d+)x(\d+)x(\d+), spacing ([\d.]+)')
    cases = [('esp', *case) for case in ESP_CASES] + [('pme', *case) for case in PME_CASES]
    for engine, name, order, spacing, tolerance in cases:
        gmx, run_env = engines[engine]
        case_dir = output / name
        case_dir.mkdir()
        charges = {}
        dimensions = None
        for state, topology in (('charged', source / 'topol.top'),
                                ('neutral', neutral_tops[engine])):
            stem = case_dir / state
            mdp = case_dir / f'{state}.mdp'
            write_mdp(mdp, base_mdp, order, spacing, tolerance)
            command = [gmx, 'grompp', '-f', mdp, '-c', source / 'em.gro', '-p', topology,
                       '-o', stem.with_suffix('.tpr'), '-po', case_dir / f'{state}-resolved.mdp']
            if state == 'charged':
                command += ['-pp', case_dir / 'expanded.top']
            else:
                command += ['-maxwarn', '1']
            call(command, run_env, case_dir / f'{state}-grompp.log')
            log = (case_dir / f'{state}-grompp.log').read_text()
            if state == 'neutral':
                if 'System has non-zero total charge' in log:
                    raise ValueError(f'Neutralized topology is still charged in {name}')
                warnings = [line for line in log.splitlines() if line.startswith('WARNING ')]
                if len(warnings) != 1 or 'system without' not in log.lower() or 'charges.' not in log:
                    raise ValueError(f'Neutral grompp emitted an unexpected warning in {name}')
            match = grid_pattern.search(log)
            if match:
                dims = tuple(int(value) for value in match.groups()[:3])
                if dimensions is not None and dims != dimensions:
                    raise ValueError(f'Charged/neutral grids differ in {name}')
                dimensions = dims
            run_prefix = case_dir / state
            call([gmx, 'mdrun', '-s', stem.with_suffix('.tpr'), '-deffnm', run_prefix,
                  '-rerun', source / 'em.gro', '-ntmpi', '1', '-ntomp', str(args.threads),
                  '-nb', 'cpu', '-pme', 'cpu', '-bonded', 'cpu', '-update', 'cpu',
                  '-pin', 'off', '-notunepme'], run_env, case_dir / f'{state}-mdrun.log')
            force_file = case_dir / f'{state}-forces.xvg'
            call([gmx, 'traj', '-s', stem.with_suffix('.tpr'), '-f',
                  run_prefix.with_suffix('.trr'), '-of', force_file, '-fp'],
                 run_env, case_dir / f'{state}-traj.log', 'System\n')
            charges[state] = forces(force_file)
        candidate_vectors[name] = electrostatic(charges['charged'], charges['neutral'])
        results[name] = {
            'engine': engine, 'pme_order': order, 'fourierspacing_nm': spacing,
            'ewald_rtol': tolerance, 'grid': dimensions,
            'neutralized_atom_definitions': neutralized[engine],
        }
        print(f'COMPLETE {name} grid={dimensions}', flush=True)

    pme_reference = candidate_vectors['pme_ref_p8_h004']
    pme_reference_refinement = metrics(candidate_vectors['pme_ref_p6_h006'], pme_reference)
    for name in (case[0] for case in ESP_CASES):
        results[name]['electrostatic_error'] = metrics(candidate_vectors[name], pme_reference)
        results[name]['meets_1e-4_gate'] = results[name]['electrostatic_error']['relative_l2'] <= ACCURACY_LIMIT
    eligible = [name for name in (case[0] for case in ESP_CASES)
                if results[name]['meets_1e-4_gate']]
    selected = min(eligible, key=lambda name: math.prod(results[name]['grid'])) if eligible else None
    report = {
        'scope': 'one frozen FcRn frame; electrostatic force isolated by charged-minus-charge-off reruns per engine',
        'accuracy_gate_relative_l2': ACCURACY_LIMIT,
        'reference': 'PME order 8, spacing 0.04 nm, ewald-rtol 1e-12',
        'pme_reference_refinement': pme_reference_refinement,
        'pme_reference_converged_to_1e-5': pme_reference_refinement['relative_l2'] <= 1e-5,
        'source_sha256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                          for name in ('nvt_50k.mdp', 'em.gro', 'topol.top')},
        'neutralized_atom_definitions': neutralized,
        'cases': results,
        'smallest_mesh_candidate_meeting_force_gate': selected,
        'performance_measured': False,
        'limitations': [
            'single fixed coordinate frame; not a trajectory or thermodynamic validation',
            'ESP and PME use different engine versions; charge-off subtraction isolates electrostatics but not all implementation differences',
            'screen varies grid/order only at rcoulomb 1.0 nm; cutoff tuning is a separate stage',
        ],
    }
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--esp-gmx', type=Path, required=True)
    parser.add_argument('--pme-gmx', type=Path, required=True)
    parser.add_argument('--esp-libs', type=Path, required=True)
    parser.add_argument('--pme-libs', type=Path, required=True)
    parser.add_argument('--esp-top', type=Path, required=True)
    parser.add_argument('--pme-top', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    main(parser.parse_args())
