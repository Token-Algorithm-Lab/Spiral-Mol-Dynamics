"""Bounded stock GPU PME screen at the frozen ESP engineering accuracy gate."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from validate_fcrn_native_p6 import BASE, environment, run
from validate_fcrn_esp_force_gate import sha, atoms_from_topology, groups_for, compare
from analyze_fcrn_force_gate import cavity_mapping
from scan_fcrn_esp_accuracy import forces, electrostatic
from audit_fcrn_esp_energy import read_energy, electrostatic_energy
from audit_fcrn_esp_virial import read_virial, tensor_difference
from repair_fcrn_chargeoff_gate import check, differences

STOCK_ROOT = Path('/home/ubuntu/spiral-fcrn-profile-20260923')
STOCK = STOCK_ROOT / 'opt/gromacs-2026.3-cuda/bin/gmx'
CANDIDATES = [(96, 1e-5), (120, 1e-5), (144, 1e-5),
              (120, 1e-6), (144, 1e-6), (168, 1e-6), (192, 1e-6)]
FRAMES = ('em', 'nvt_5k', 'nvt_50k')
EXTENSION = [(240, 1e-6), (288, 1e-6), (320, 1e-6)]


def stock_env(gpu=0, threads=1):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GMX_', 'SPIRAL_'))}
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1',
               GMX_PRINT_LONGFORMAT='1',
               LD_LIBRARY_PATH=f'{STOCK_ROOT}/envs/gromacs-2026-cuda/lib:{STOCK_ROOT}/opt/gromacs-2026.3-cuda/lib',
               GMXLIB=str(STOCK_ROOT / 'opt/gromacs-2026.3-cuda/share/gromacs/top'))
    return env


def idle(gpu=0):
    status = subprocess.check_output(['nvidia-smi', '-i', str(gpu),
        '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    if int(status.strip().split(',')[2]) != 0:
        raise RuntimeError('GPU is occupied: ' + status)
    return status.strip()


def compile_helper(build, out):
    flags = {}
    for line in (BASE / 'build/src/gromacs/CMakeFiles/libgromacs.dir/flags.make').read_text().splitlines():
        if ' = ' in line:
            key, value = line.split(' = ', 1)
            flags[key] = shlex.split(value)
    env = environment(build, out, 0)
    helper = out / 'matched_input'
    run(['g++', '-std=c++17', *flags['CXX_DEFINES'], *flags['CXX_INCLUDES'],
         Path(__file__).with_name('fcrn_matched_input.cpp'), '-L' + str(BASE / 'build/lib'),
         '-Wl,-rpath,' + str(build), '-lgromacs', '-o', helper], env, out, 'build-helper')
    return helper, env


def checked_variant(helper, env, original, target, mode, order, mesh, rtol, zero=0):
    run([helper, original, target, mode, str(order), str(mesh), str(rtol), str(zero)],
        env, target.parent, target.stem + '-prepare')
    check([BASE / 'build/bin/gmx', 'check', '-s1', original, '-s2', target, '-tol', '0', '-abstol', '0'],
          env, target.parent, target.stem + '-check')
    diff = differences(target.with_name(target.stem + '-check.txt'))
    fields = ('inputrec->pme_order', 'inputrec->nkx', 'inputrec->nky', 'inputrec->nkz', 'inputrec->ewald_rtol')
    if mode == 'timing':
        fields += ('inputrec->nstfout', 'inputrec->nstxout', 'inputrec->nstvout',
                   'inputrec->nstenergy', 'inputrec->nstcalcenergy', 'inputrec->nstlog')
    bad = [line for line in diff if not line.startswith(fields)
           and not (zero and re.match(r'atom\.qB?\[.* - 0\.0+e\+00\)', line))]
    if bad or (mode == 'roundtrip' and diff):
        raise ValueError('Unapproved TPR mutation: ' + repr((bad or diff)[:10]))
    return {'sha256': sha(target), 'diff_count': len(diff),
            'noncharge_changes': [line for line in diff if not line.startswith('atom.q')]}


def main(args):
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    build = args.esp_build.resolve(); inputs = build / 'inputs'
    manifest = json.loads((inputs / 'manifest.json').read_text())
    for name, record in manifest['files'].items():
        if sha(inputs / name) != record['sha256']:
            raise ValueError('Input hash mismatch: ' + name)
    prior = json.loads((build / 'validation/report.json').read_text())
    if set(prior['frames']) != set(FRAMES) or not all(f['passed'] for f in prior['frames'].values()):
        raise ValueError('ESP three-frame gate required')
    env = stock_env(args.gpu)
    plan = EXTENSION if args.extension else CANDIDATES
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'gpu': idle(args.gpu),
              'scope': 'Unmodified stock 2026.3 GPU PME; same three frozen references as ESP p6/72',
              'gate': 1e-4, 'candidate_plan': plan, 'selection': 'EM first; survivors all three frames; timing only after all gates pass',
              'input_manifest_sha256': sha(inputs / 'manifest.json'),
              'esp_gate_sha256': sha(build / 'validation/report.json'), 'script_sha256': sha(Path(__file__)),
              'cases': {}}
    def save(): (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    save()
    run([STOCK, '--version'], env, out, 'stock-version')
    loaded = run(['ldd', STOCK], env, out, 'stock-ldd')
    stock_libs = re.findall(r'=> (/\S*libgromacs\.so\S*)', loaded)
    if len(stock_libs) != 1 or str(STOCK_ROOT / 'opt') not in stock_libs[0]:
        raise ValueError('Wrong stock runtime')
    report['engine_sha256'] = {str(p): sha(p) for p in (STOCK, Path(stock_libs[0]))}
    helper, helper_env = compile_helper(build, out)
    report['roundtrip'] = checked_variant(helper, helper_env, inputs / 'charged.tpr', out / 'roundtrip.tpr', 'roundtrip', 6, 72, 1e-5)
    atoms = atoms_from_topology(inputs / 'pme-expanded.top'); groups = groups_for(atoms)
    cavity, mapping = cavity_mapping(atoms, inputs / '6C97.cif', inputs / 'ucb_cavity_residues.json')
    groups['ucb_cavity'] = cavity
    groups['ucb_cavity_heavy'] = [i for i in cavity if not atoms[i]['atom_name'].lstrip('0123456789').startswith('H')]
    report['cavity_mapping'] = mapping
    refs = {frame: electrostatic(*(forces(inputs / 'reference' / frame / (s + '-forces.xvg'))
                                  for s in ('charged', 'neutral'))) for frame in FRAMES}
    for mesh, rtol in plan:
        name = f'p4_{mesh}_rtol{rtol:.0e}'
        folder = out / name; folder.mkdir()
        case = {'mesh': mesh, 'rtol': rtol, 'inputs': {}, 'frames': {}, 'passed': False}
        report['cases'][name] = case
        for state in ('charged', 'neutral'):
            case['inputs'][state] = checked_variant(helper, helper_env, inputs / 'charged.tpr',
                folder / (state + '.tpr'), 'screen', 4, mesh, rtol, int(state == 'neutral'))
        for frame in FRAMES:
            states = {}; vectors = {}; frame_dir = folder / frame; frame_dir.mkdir()
            for state in ('charged', 'neutral'):
                idle(args.gpu)
                work = frame_dir / state; work.mkdir(); tpr = folder / (state + '.tpr')
                command = [STOCK, 'mdrun', '-s', tpr, '-rerun', inputs / 'frames' / (frame + '.gro'),
                           '-deffnm', work / 'run', '-nsteps', '1', '-ntmpi', '1', '-ntomp', '1',
                           '-nb', 'gpu', '-pme', 'gpu', '-bonded', 'cpu', '-update', 'cpu',
                           '-pin', 'off', '-notunepme', '-debug', '1']
                log = run(command, env, work, 'mdrun')
                if 'SPIRAL' in log or 'Finished mdrun' not in (work / 'run.log').read_text():
                    raise ValueError('Unexpected stock path or incomplete run')
                debug = list(work.glob('*.debug'))
                if len(debug) != 1: raise ValueError('Missing virial debug')
                run([STOCK, 'energy', '-f', work / 'run.edr', '-o', work / 'energy.xvg', '-dp'],
                    env, work, 'energy', ' '.join(map(str, range(1, 12))) + '\n0\n')
                run([STOCK, 'traj', '-s', tpr, '-f', work / 'run.trr', '-of', work / 'forces.xvg', '-fp'],
                    env, work, 'forces', 'System\n')
                vectors[state] = forces(work / 'forces.xvg')
                states[state] = dict(read_energy((work / 'energy.xvg').read_text()),
                    virial_kj_mol=read_virial(debug[0].read_text()), command=list(map(str, command)),
                    force_sha256=sha(work / 'forces.xvg'), debug_sha256=sha(debug[0]))
            force = compare(electrostatic(vectors['charged'], vectors['neutral']), refs[frame], atoms, groups)
            energy = electrostatic_energy(**states)
            ref = manifest['references'][frame]
            energy['relative_difference'] = abs(energy['electrostatic_kj_mol'] / ref['electrostatic_energy_kj_mol'] - 1)
            tensor = [[c - n for c, n in zip(cr, nr)] for cr, nr in
                      zip(states['charged']['virial_kj_mol'], states['neutral']['virial_kj_mol'])]
            virial = tensor_difference(tensor, ref['electrostatic_virial_kj_mol'])
            passed = (all(g['relative_l2'] <= 1e-4 for g in force['groups'].values())
                      and energy['relative_difference'] <= 1e-4 and virial['relative_frobenius'] <= 1e-4)
            case['frames'][frame] = dict(states=states, force=force, energy=energy, virial=virial, passed=passed)
            save()
            print(json.dumps(dict(case=name, frame=frame, passed=passed,
                force={g: force['groups'][g]['relative_l2'] for g in ('all', 'protein', 'ucb_cavity', 'ions')},
                energy=energy['relative_difference'], virial=virial['relative_frobenius'])), flush=True)
            if not passed: break
        case['passed'] = len(case['frames']) == 3 and all(f['passed'] for f in case['frames'].values())
        save()
    report['eligible'] = [name for name, case in report['cases'].items() if case['passed']]
    report['complete'] = True; save()
    print('ELIGIBLE', report['eligible'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--esp-build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--extension', action='store_true', help='Bounded 240/288/320 follow-up after the first seven candidates failed')
    main(parser.parse_args())
