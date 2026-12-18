"""Repair PME charge-off controls in compiled TPRs, then re-score saved forces."""
import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path

from validate_fcrn_esp_force_gate import HOME, SOURCE, SCAN, engine, run, sha, dump, atoms_from_topology, groups_for, compare
from analyze_fcrn_force_gate import cavity_mapping
from scan_fcrn_esp_accuracy import forces, electrostatic


def differences(log):
    return [line for line in log.read_text().splitlines()
            if re.search(r'\([^()]* - [^()]*\)', line) and not line.startswith('GROMACS reminds')]


def check(command, env, work, name):
    # Keep stderr separate: GROMACS quotes can otherwise split buffered diff lines.
    with (work / (name + '.txt')).open('w') as stdout, (work / (name + '-stderr.txt')).open('w') as stderr:
        subprocess.run([str(v) for v in command], env=env, cwd=work, stdout=stdout,
                       stderr=stderr, check=True, timeout=120)


def main(args):
    gate, out = args.gate.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    build = HOME / 'build/gromacs-2026.3-double-reference'
    runtime = engine('double', build / 'bin/gmx_d', build / 'lib', out)
    stock = engine('stock', HOME / 'opt/gromacs-2026.3-cuda/bin/gmx', HOME / 'opt/gromacs-2026.3-cuda/lib', out)
    ninja = (build / 'build.ninja').read_text()
    block = re.search(r'build [^\n]*tools/convert_tpr.cpp.o:.*?(?=\n\n)', ninja, re.S).group()
    includes = shlex.split(re.search(r'  INCLUDES = (.*)', block).group(1))
    defines = shlex.split(re.search(r'  DEFINES = (.*)', block).group(1))
    cpp = HOME / 'tpr_chargeoff.cpp'
    helper = out / 'tpr_chargeoff'
    command = ['g++', '-std=c++17', '-O2', *defines, *includes, cpp, '-o', helper,
               '-L' + str(build / 'lib'), '-lgromacs_d', '-Wl,-rpath,' + str(build / 'lib')]
    run(command, runtime[1], out, 'build-helper')
    prior = json.loads((gate / 'report.json').read_text())
    atoms = atoms_from_topology(SCAN / 'pme-expanded.top')
    groups = groups_for(atoms)
    indices, mapping = cavity_mapping(atoms, HOME / '6C97.cif', HOME / 'ucb_cavity_residues.json')
    groups['ucb_cavity'] = indices
    groups['ucb_cavity_heavy'] = [i for i in indices if not atoms[i]['atom_name'].lstrip('0123456789').startswith('H')]
    report = {'scope': 'compiled TPR charge-only mutation; reuse unchanged charged force artifacts',
              'script_sha256': sha(Path(__file__)), 'helper_source_sha256': sha(cpp),
              'helper_binary_sha256': sha(helper), 'build_command': [str(x) for x in command],
              'original_gate_sha256': sha(gate / 'report.json'), 'cavity_mapping': mapping,
              'engines': {'double': runtime[2], 'stock': stock[2]},
              'controls': {}, 'reference_checks': {}, 'comparisons': {},
              'limitations': ['three stored snapshots', 'energy/virial and trajectory acceptance not performed',
                              'old ESP charge-off topology retained only after gmx check rejects any changed interactions',
                              'not a performance benchmark or a complete validation of the electrostatics implementation']}
    vectors = {}
    for case in ('dp_p8_280', 'dp_p8_560', 'dp_p6_192', 'stock_p6_96'):
        work = out / case
        work.mkdir()
        first = next(iter(prior['cases'][case].values()))
        charged_tpr = Path(first['states']['charged']['tpr'])
        roundtrip, zero = work / 'roundtrip.tpr', work / 'zeroq.tpr'
        run([helper, charged_tpr, roundtrip, zero], runtime[1], work, 'zeroq')
        check([runtime[0], 'check', '-s1', charged_tpr, '-s2', roundtrip, '-tol', '0', '-abstol', '0'], runtime[1], work, 'roundtrip-check')
        if differences(work / 'roundtrip-check.txt'):
            raise ValueError('Compiled TPR roundtrip changed content')
        check([runtime[0], 'check', '-s1', charged_tpr, '-s2', zero, '-tol', '0', '-abstol', '0'], runtime[1], work, 'zeroq-check')
        diff = differences(work / 'zeroq-check.txt')
        if not diff or any(not re.match(r'atom\.qB?\[.* - 0\.0+e\+00\)', line) for line in diff):
            raise ValueError('Charge-off TPR changed fields other than q/qB')
        record = {'charged_tpr_sha256': sha(charged_tpr), 'zeroq_tpr_sha256': sha(zero),
                  'roundtrip_exact_gmx_check': True, 'charge_only_change_count': len(diff), 'frames': {}}
        gmx, env, _ = stock if case == 'stock_p6_96' else runtime
        for frame, frame_info in prior['cases'][case].items():
            folder = work / frame
            folder.mkdir()
            prefix = folder / 'neutral'
            gro = Path(prior['frames'][frame]['path'])
            if sha(gro) != frame_info['gro_sha256']:
                raise ValueError('Frame identity changed')
            command = [gmx, 'mdrun', '-s', zero, '-rerun', gro, '-deffnm', prefix,
                       '-ntmpi', '1', '-ntomp', '4', '-nb', 'cpu', '-pme', 'cpu', '-bonded', 'cpu',
                       '-update', 'cpu', '-pin', 'off', '-notunepme']
            run(command, env, folder, 'neutral-mdrun')
            force_path = folder / 'neutral-forces.xvg'
            run([gmx, 'traj', '-s', zero, '-f', prefix.with_suffix('.trr'), '-of', force_path, '-fp'],
                env, folder, 'neutral-traj', 'System\n')
            saved = gate / case / frame / 'charged-forces.xvg'
            if sha(saved) != frame_info['states']['charged']['force_sha256']:
                raise ValueError('Saved charged force identity changed')
            vectors[case, frame] = electrostatic(forces(saved), forces(force_path))
            record['frames'][frame] = {'charged_force_sha256': sha(saved), 'neutral_force_sha256': sha(force_path),
                                       'command': [str(x) for x in command]}
            print('COMPLETE charge-only', case, frame, flush=True)
        report['controls'][case] = record
    for case in ('esp_p6_h012', 'esp_p6_h015', 'esp_p6_h018'):
        work = out / case
        work.mkdir()
        check([runtime[0], 'check', '-s1', SCAN / case / 'charged.tpr', '-s2', SCAN / case / 'neutral.tpr',
             '-tol', '0', '-abstol', '0'], runtime[1], work, 'original-chargeoff-check')
        diff = differences(work / 'original-chargeoff-check.txt')
        unexpected = [line for line in diff if not line.startswith(('atom.q[', 'atom.qB[', 'inputrec->ld_seed', 'inputrec->rlist'))]
        if unexpected:
            raise ValueError('ESP charge-off changed compiled interactions: ' + repr(unexpected[:5]))
        report['controls'][case] = {'unexpected_interaction_differences': unexpected,
                                    'noncharge_differences': [v for v in diff if not v.startswith('atom.q')]}
        for frame in prior['frames']:
            folder = gate / case / frame
            for state in ('charged', 'neutral'):
                if sha(folder / (state + '-forces.xvg')) != prior['cases'][case][frame]['states'][state]['force_sha256']:
                    raise ValueError('ESP force artifact identity changed')
            vectors[case, frame] = electrostatic(forces(folder / 'charged-forces.xvg'), forces(folder / 'neutral-forces.xvg'))
    report['reference_checks']['dp280_vs_dp560_em'] = compare(vectors['dp_p8_280', 'em'], vectors['dp_p8_560', 'em'], atoms, groups)
    for frame in prior['frames']:
        report['reference_checks']['dp192_vs_dp280_' + frame] = compare(vectors['dp_p6_192', frame], vectors['dp_p8_280', frame], atoms, groups)
        ref = vectors['dp_p8_560', 'em'] if frame == 'em' else vectors['dp_p8_280', frame]
        for case in ('stock_p6_96', 'esp_p6_h012', 'esp_p6_h015', 'esp_p6_h018'):
            result = compare(vectors[case, frame], ref, atoms, groups)
            report['comparisons'][case + '/' + frame] = result
            print(case, frame, {g: result['groups'][g]['relative_l2'] for g in ('all', 'protein', 'ucb_cavity')}, flush=True)
    gate_groups = ('all', 'protein', 'protein_heavy', 'Protein_chain_A', 'Protein_chain_B', 'ucb_cavity', 'ucb_cavity_heavy')
    report['force_screen_threshold'] = 1e-4
    report['force_screen_groups'] = gate_groups
    report['force_screen_1e4'] = {case: all(report['comparisons'][case + '/' + frame]['groups'][group]['relative_l2'] <= 1e-4
                                          for frame in prior['frames'] for group in gate_groups)
                                for case in ('stock_p6_96', 'esp_p6_h012', 'esp_p6_h015', 'esp_p6_h018')}
    dump(out / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
