"""Bounded FcRn force gate: subgroup localization and double-precision cross-checks.

Run on the eight-V100 host, CPU-only. Existing TPRs/GRO frames stay unchanged.
Double precision is an independent numerical path, not an independent MD code.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

from scan_fcrn_esp_accuracy import forces, metrics, electrostatic


HOME = Path('/home/ubuntu')
SOURCE = HOME / 'Spiral-Mol-Dynamics-smoke/artifacts/fcrn_gromacs/native_6c97_ab_gmx'
SCAN = HOME / 'esp-equal-error-screen-20260924-fixed-v2'
AUDIT = HOME / 'fcrn-pme-reference-kernel-audit-20260925'
DEPS = HOME / 'envs/gromacs-2026-cuda/lib'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atoms_from_topology(path):
    definitions, molecules, section, current = {}, [], '', None
    for line in path.read_text().splitlines():
        text = line.split(';', 1)[0].strip()
        if not text or text.startswith('#'):
            continue
        if text.startswith('['):
            section = text.strip('[] ').lower()
            continue
        values = text.split()
        if section == 'moleculetype':
            current = values[0]
            definitions[current] = []
        elif section == 'atoms':
            definitions[current].append({
                'molecule_type': current, 'residue_number': int(values[2]),
                'residue_name': values[3], 'atom_name': values[4],
                'charge': float(values[6]),
            })
        elif section == 'molecules':
            molecules.append((values[0], int(values[1])))
    atoms = []
    for name, count in molecules:
        for copy in range(count):
            for item in definitions[name]:
                atoms.append(dict(item, atom_index_1based=len(atoms) + 1, molecule_copy_1based=copy + 1))
    if len(atoms) != 116766:
        raise ValueError(f'Unexpected expanded atom count: {len(atoms)}')
    return atoms


def groups_for(atoms):
    groups = {'all': list(range(len(atoms))), 'protein': [], 'protein_heavy': [], 'water': [], 'ions': []}
    for i, atom in enumerate(atoms):
        name = atom['molecule_type']
        if name.startswith('Protein'):
            groups['protein'].append(i)
            groups.setdefault(name, []).append(i)
            if not atom['atom_name'].lstrip('0123456789').startswith('H'):
                groups['protein_heavy'].append(i)
        elif name == 'SOL':
            groups['water'].append(i)
        elif name.upper() in ('NA', 'CL'):
            groups['ions'].append(i)
        else:
            raise ValueError(f'Unclassified molecule {name}')
    if any(not indices for indices in groups.values()):
        raise ValueError('An expected group is empty')
    return groups


def compare(candidate, reference, atoms, groups):
    if len(candidate) != len(reference) or len(candidate) != len(atoms) * 3:
        raise ValueError('Force length mismatch')
    stats = {}
    for name, indices in groups.items():
        c = [candidate[3 * i + k] for i in indices for k in range(3)]
        r = [reference[3 * i + k] for i in indices for k in range(3)]
        stats[name] = dict(metrics(c, r), atom_count=len(indices))
    norms = [math.sqrt(sum((candidate[3*i+k] - reference[3*i+k])**2 for k in range(3)))
             for i in range(len(atoms))]
    top = []
    for i in sorted(range(len(atoms)), key=lambda i: norms[i], reverse=True)[:20]:
        top.append(dict(atoms[i], difference_norm_kj_mol_nm=norms[i],
                        reference_norm_kj_mol_nm=math.sqrt(sum(reference[3*i+k]**2 for k in range(3)))))
    return {'groups': stats, 'largest_20_atoms': top}


def old_vector(folder, pattern='{state}-forces.xvg'):
    return electrostatic(*(forces(folder / pattern.format(state=state)) for state in ('charged', 'neutral')))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def run(command, env, work, name, stdin=None):
    with (work / (name + '.txt')).open('w') as log:
        subprocess.run([str(x) for x in command], env=env, cwd=work, input=stdin,
                       text=True, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)


def engine(name, gmx, libs, out):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GMX_', 'SPIRAL_'))}
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
               LD_LIBRARY_PATH=str(libs) + ':' + str(DEPS), GMX_MAXBACKUP='-1',
               GMXLIB=str(HOME / 'opt/gromacs-2026.3-cuda/share/gromacs/top'))
    if name == 'stock':
        env['GMX_NBNXN_EWALD_ANALYTICAL'] = '1'
    run([gmx, '--version'], env, out, name + '-version')
    run(['ldd', gmx], env, out, name + '-ldd')
    dependencies = {}
    for line in (out / (name + '-ldd.txt')).read_text().splitlines():
        if '=>' in line:
            lib, target = line.split('=>', 1)
            path = Path(target.strip().split()[0])
            if path.is_file():
                dependencies[lib.strip()] = {'path': str(path.resolve()), 'sha256': sha(path)}
    libname = 'libgromacs_d.so.11' if name == 'double' else 'libgromacs.so.11'
    if dependencies.get(libname, {}).get('path') != str((libs / libname).resolve()):
        raise ValueError(f'Unexpected {name} engine library')
    if name == 'double':
        version = (out / 'double-version.txt').read_text()
        if not re.search(r'Precision:\s+double', version) or not re.search(r'SIMD instructions:\s+None', version):
            raise ValueError('Reference must be double precision with SIMD disabled')
    return gmx, env, {'binary_sha256': sha(gmx), 'dependencies': dependencies,
                      'environment': {k: env[k] for k in ('CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'OMP_NUM_THREADS', 'GMXLIB')}}


def rerun(case, frame, tprs, gro, runtime, out, resume=False):
    gmx, env, _ = runtime
    work = out / case / frame
    work.mkdir(parents=True, exist_ok=resume)
    receipt_file = work / 'receipt.json'
    if resume and receipt_file.is_file():
        receipt = json.loads(receipt_file.read_text())
        if receipt['gro_sha256'] != sha(gro):
            raise ValueError('Cached coordinate identity changed')
        for state, tpr in tprs.items():
            if receipt['states'][state]['tpr_sha256'] != sha(tpr):
                raise ValueError('Cached TPR identity changed')
            if receipt['states'][state]['force_sha256'] != sha(work / (state + '-forces.xvg')):
                raise ValueError('Cached force identity changed')
        print(f'REUSED {case}/{frame}', flush=True)
        return old_vector(work), receipt
    states, receipt = {}, {'gro_sha256': sha(gro), 'states': {}}
    for state, tpr in tprs.items():
        prefix = work / state
        cmd = [gmx, 'mdrun', '-s', tpr, '-rerun', gro, '-deffnm', prefix,
               '-ntmpi', '1', '-ntomp', '4', '-nb', 'cpu', '-pme', 'cpu',
               '-bonded', 'cpu', '-update', 'cpu', '-pin', 'off', '-notunepme']
        run(cmd, env, work, state + '-mdrun')
        force_path = work / (state + '-forces.xvg')
        run([gmx, 'traj', '-s', tpr, '-f', prefix.with_suffix('.trr'), '-of', force_path, '-fp'],
            env, work, state + '-traj', 'System\n')
        states[state] = forces(force_path)
        log = prefix.with_suffix('.log').read_text()
        if 'Finished mdrun' not in log:
            raise ValueError('Incomplete rerun')
        receipt['states'][state] = {'tpr': str(tpr), 'tpr_sha256': sha(tpr),
                                    'force_sha256': sha(force_path), 'command': [str(x) for x in cmd],
                                    'kernel_log': [line.strip() for line in log.splitlines()
                                                   if any(s in line for s in ('NxN ', 'Gaussian width', 'kernels', 'fourier-n'))]}
    vector = electrostatic(states['charged'], states['neutral'])
    dump(work / 'receipt.json', receipt)
    print(f'COMPLETE {case}/{frame}', flush=True)
    return vector, receipt


def tpr_pair(folder, pattern='{state}.tpr'):
    return {state: folder / pattern.format(state=state) for state in ('charged', 'neutral')}


def main(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    previous = json.loads((out / 'report.json').read_text()) if args.resume else None
    atoms = atoms_from_topology(SCAN / 'pme-expanded.top')
    groups = groups_for(atoms)
    for filename in ('em.gro', 'nvt_5k.gro', 'nvt_50k.gro'):
        lines = (SOURCE / filename).read_text().splitlines()
        if int(lines[1]) != len(atoms):
            raise ValueError('Coordinate atom count mismatch')
        for atom, line in zip(atoms, lines[2:2+len(atoms)]):
            if atom['atom_name'] != line[10:15].strip() or atom['residue_name'] != line[5:10].strip():
                raise ValueError(f'Coordinate/topology ordering mismatch in {filename}: {atom}')
    existing = {}
    reference = old_vector(AUDIT / 'p8_560_rtol12/table')
    for name in ('esp_p6_h012', 'esp_p6_h015', 'esp_p6_h018'):
        existing[name] = compare(old_vector(SCAN / name), reference, atoms, groups)
    existing['stock_p6_96'] = compare(old_vector(AUDIT / 'p6_96_rtol5/analytical'), reference, atoms, groups)
    dump(out / 'existing-localization.json', existing)
    print(json.dumps({name: {'protein_relative_l2': v['groups']['protein']['relative_l2'],
                            'largest_atom': v['largest_20_atoms'][0]} for name, v in existing.items()}), flush=True)
    if args.localize_only:
        return

    double_build = HOME / 'build/gromacs-2026.3-double-reference'
    runtimes = {
        'double': engine('double', double_build / 'bin/gmx_d', double_build / 'lib', out),
        'stock': engine('stock', HOME / 'opt/gromacs-2026.3-cuda/bin/gmx', HOME / 'opt/gromacs-2026.3-cuda/lib', out),
        'esp': engine('esp', HOME / 'fcrn-gpu-esp-candidate-20260923T1540/gmx', HOME / 'fcrn-gpu-esp-candidate-20260923T1540', out),
    }
    if previous:
        for name, runtime in runtimes.items():
            for field in ('binary_sha256', 'dependencies'):
                if runtime[2][field] != previous['engines'][name][field]:
                    raise ValueError('Cannot resume with changed engine identity')
    frames = {'em': SOURCE / 'em.gro', 'nvt_5k': SOURCE / 'nvt_5k.gro', 'nvt_50k': SOURCE / 'nvt_50k.gro'}
    cases = {
        'dp_p8_280': ('double', tpr_pair(SCAN / 'pme_ref_p8_h004'), tuple(frames)),
        'dp_p8_560': ('double', tpr_pair(HOME / 'esp-pme-reference-refine-20260924-corrected-v2/pme_ref_p8_h002'), ('em',)),
        'dp_p6_192': ('double', tpr_pair(SCAN / 'pme_ref_p6_h006'), tuple(frames)),
        'stock_p6_96': ('stock', tpr_pair(HOME / 'fcrn-stock-pme-trace-20260925-v2', '{state}/input.tpr'), tuple(frames)),
    }
    for name in ('esp_p6_h012', 'esp_p6_h015', 'esp_p6_h018'):
        cases[name] = ('esp', tpr_pair(SCAN / name), tuple(frames))
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'script_sha256': sha(Path(__file__)),
              'engines': {name: value[2] for name, value in runtimes.items()},
              'frames': {name: {'path': str(path), 'sha256': sha(path)} for name, path in frames.items()},
              'group_counts': {name: len(indices) for name, indices in groups.items()},
              'cases': {}, 'reference_checks': {}, 'candidate_comparisons': {},
              'limitations': ['three stored GRO snapshots, not independent equilibrium samples or a trajectory validation',
                              'GRO coordinates have their stored precision; no reconstruction of original trajectory precision',
                              'same single-precision input TPRs read by double engine to preserve input identity',
                              'no GPU timing or speedup conclusion', 'force gate only; no energy/virial acceptance yet',
                              'double scalar/table path is not an independent electrostatics implementation',
                              'no predefined FcRn pocket atom selection; report protein chains and heavy atoms instead']}
    if previous:
        report['resumed_from_script_sha256'] = previous['script_sha256']
        report['resume_note'] = 'Set GMXLIB for gmx traj residue classification; completed forces reused only after hash verification.'
    vectors = {}
    for name, (engine_name, tprs, selected_frames) in cases.items():
        report['cases'][name] = {}
        for frame in selected_frames:
            vector, receipt = rerun(name, frame, tprs, frames[frame], runtimes[engine_name], out, args.resume)
            vectors[name, frame] = vector
            report['cases'][name][frame] = receipt
            if name == 'dp_p8_560':
                report['reference_checks']['dp_280_vs_560_em'] = compare(vectors['dp_p8_280', 'em'], vector, atoms, groups)
                report['reference_checks']['mixed_table560_vs_dp560_em'] = compare(reference, vector, atoms, groups)
            elif name == 'dp_p6_192':
                report['reference_checks']['dp_192_vs_280_' + frame] = compare(vector, vectors['dp_p8_280', frame], atoms, groups)
            elif name == 'stock_p6_96' or name.startswith('esp_'):
                ref = vectors['dp_p8_560', 'em'] if frame == 'em' else vectors['dp_p8_280', frame]
                result = compare(vector, ref, atoms, groups)
                if name.startswith('esp_') and frame == 'em':
                    result['replay_vs_historical'] = metrics(vector, old_vector(SCAN / name))
                    if result['replay_vs_historical']['relative_l2'] > 1e-6:
                        raise ValueError('ESP engine did not reproduce historical frozen-frame force')
                report['candidate_comparisons'][name + '/' + frame] = result
                print(json.dumps({'case': name, 'frame': frame, 'groups': result['groups']}), flush=True)
            dump(out / 'report.json', report)
    report['completed_utc'] = datetime.now(timezone.utc).isoformat()
    report['force_screen_1e4'] = {
        name: all(report['candidate_comparisons'][name + '/' + frame]['groups'][group]['relative_l2'] <= 1e-4
                  for frame in frames for group in ('all', 'protein', 'protein_heavy', 'Protein_chain_A', 'Protein_chain_B'))
        for name in ('stock_p6_96', 'esp_p6_h012', 'esp_p6_h015', 'esp_p6_h018')}
    dump(out / 'report.json', report)
    print(json.dumps({'completed': report['completed_utc'], 'force_screen_1e4': report['force_screen_1e4']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--localize-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
