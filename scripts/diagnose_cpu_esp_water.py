"""Static water diagnostics: charge-off subtraction and independent mesh refinement."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from compare_cpu_esp_water import ESP, PME, PME_ROOT, ROOT, force, run


def zero_charges(text):
    section = None
    count = 0
    lines = []
    for line in text.splitlines():
        data = line.split(';', 1)[0].strip()
        if data.startswith('['):
            section = data.strip('[] ').lower()
        elif section == 'atoms' and data:
            fields = data.split()
            if len(fields) != 8:
                raise ValueError('Expected explicit single-state water atoms')
            fields[6] = '0.0'
            line = ' '.join(fields)
            count += 1
        lines.append(line)
    if count != 3:
        raise ValueError(f'Expected three water atom definitions, got {count}')
    return '\n'.join(lines) + '\n'


def subtract(a, b):
    if len(a) != len(b):
        raise ValueError('Force shape mismatch')
    return [x-y for x, y in zip(a, b)]


def metrics(a, b):
    delta = subtract(a, b)
    squares = sum(x*x for x in delta)
    return {'relative_l2': math.sqrt(squares / sum(x*x for x in b)),
            'rms_component_kj_mol_nm': math.sqrt(squares / len(delta)),
            'max_atom_norm_kj_mol_nm': max(math.sqrt(sum(x*x for x in delta[i:i+3]))
                                          for i in range(0, len(delta), 3))}


def main(source, output):
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4')
    env['LD_LIBRARY_PATH'] = str(PME_ROOT/'envs/gromacs-2026-cuda/lib') + ':' + env.get('LD_LIBRARY_PATH', '')
    env['GMXLIB'] = str(ROOT/'author-filtered/share/top')
    run([ESP, 'grompp', '-f', source/'esp_strict.mdp', '-c', source/'water.gro',
         '-p', source/'water.top', '-pp', output/'charged.top', '-o', output/'preprocess.tpr'],
        output/'preprocess.log', env)
    (output/'neutral.top').write_text(zero_charges((output/'charged.top').read_text()))
    base = {}
    for line in (source/'esp_strict.mdp').read_text().splitlines():
        if '=' in line:
            key, value = line.split('=', 1)
            base[key.strip()] = value.strip()
    cases = [
        ('pme_fine', PME, False, '1e-10', '8', '0.025'),
        ('pme_zero', PME, True, '1e-10', '8', '0.025'),
        ('esp_zero', ESP, True, '1e-5', '6', '0.12'),
        ('esp_h012', ESP, False, '1e-5', '6', '0.12'),
        ('esp_h006', ESP, False, '1e-5', '6', '0.06'),
        ('esp_h0025', ESP, False, '1e-5', '6', '0.025'),
        ('esp_tol6', ESP, False, '1e-6', '8', '0.06'),
        ('esp_table', ESP, False, '1e-5', '6', '0.06'),
        ('pme_table', PME, False, '1e-10', '8', '0.025'),
        ('pme_coarser_table', PME, False, '1e-10', '6', '0.04'),
        ('pme_tol8_table', PME, False, '1e-8', '6', '0.04'),
    ]
    vectors = {}
    for name, binary, neutral, tol, order, spacing in cases:
        case_env = dict(env)
        case_env.pop('GMX_NBNXN_EWALD_TABLE', None)
        case_env.pop('GMX_NBNXN_EWALD_ANALYTICAL', None)
        case_env['GMX_NBNXN_EWALD_TABLE' if name.endswith('_table')
                 else 'GMX_NBNXN_EWALD_ANALYTICAL'] = '1'
        prefix = output/name
        params = dict(base, **{'ewald-rtol': tol, 'pme-order': order, 'fourierspacing': spacing,
                              'continuation': 'yes'})
        prefix.with_suffix('.mdp').write_text(''.join(f'{k} = {v}\n' for k, v in params.items()))
        run([binary, 'grompp', '-f', prefix.with_suffix('.mdp'), '-c', source/'water.gro',
             '-p', output/('neutral.top' if neutral else 'charged.top'), '-o', prefix.with_suffix('.tpr'),
             '-maxwarn', '1' if neutral else '0'],
            output/f'{name}-grompp.log', env)
        if neutral:
            log = (output/f'{name}-grompp.log').read_text()
            if log.count('WARNING ') != 1 or 'system without\n  charges' not in log:
                raise ValueError('Expected only the deliberate charge-free PME warning')
        run([binary, 'mdrun', '-s', prefix.with_suffix('.tpr'), '-deffnm', prefix,
             '-rerun', source/'water.gro', '-ntmpi', '1', '-ntomp', '4', '-nb', 'cpu',
             '-pme', 'cpu', '-bonded', 'cpu', '-pin', 'off', '-notunepme'],
            output/f'{name}.stdout', case_env)
        run([binary, 'traj', '-s', prefix.with_suffix('.tpr'), '-f', prefix.with_suffix('.trr'),
             '-of', output/f'{name}-forces.xvg', '-fp'], output/f'{name}-forces.log', env, 'System\n')
        vectors[name] = force(output/f'{name}-forces.xvg')
        if len(vectors[name]) != 2652*3:
            raise ValueError('Unexpected water force dimensions')
        print('COMPLETE', name, flush=True)
    reference = subtract(vectors['pme_fine'], vectors['pme_zero'])
    result = {
        'scope': 'single fixed water frame; electrostatic forces estimated by charge-off subtraction',
        'coordinate_sha256': hashlib.sha256((source/'water.gro').read_bytes()).hexdigest(),
        'non_electrostatic_engine_difference': metrics(vectors['esp_zero'], vectors['pme_zero']),
        'electrostatic_comparisons': {
            name: metrics(subtract(vectors[name], vectors['esp_zero']), reference)
            for name in ('esp_h012', 'esp_h006', 'esp_h0025', 'esp_tol6', 'esp_table')},
        'pme_table_vs_analytical': metrics(vectors['pme_table'], vectors['pme_fine']),
        'pme_table_mesh_refinement': metrics(vectors['pme_coarser_table'], vectors['pme_table']),
        'pme_table_tolerance_refinement': metrics(vectors['pme_tol8_table'], vectors['pme_table']),
        'electrostatic_vs_table_reference': {
            name: metrics(subtract(vectors[name], vectors['esp_zero']),
                          subtract(vectors['pme_table'], vectors['pme_zero']))
            for name in ('esp_h012', 'esp_h006', 'esp_h0025', 'esp_tol6', 'esp_table')},
        'full_accuracy_validated': False,
    }
    (output/'diagnostic.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.source.resolve(), args.output.resolve())
