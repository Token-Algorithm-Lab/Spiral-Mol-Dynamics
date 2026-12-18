"""Fixed-frame force virial from stock debug output, without modifying engines.

No constraint/kinetic virial is requested. Charged-minus-neutral isolates the
electrostatic force virial. Runs one selected case in a new output directory.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

from audit_fcrn_esp_energy import read_energy, electrostatic_energy
from validate_fcrn_esp_force_gate import HOME, SOURCE, engine, run, sha


GATE = HOME / 'fcrn-esp-force-gate-20260925'


def read_virial(text):
    matches = re.findall(r'^\s*vir_force\[\s*(\d+)\]\s*=\s*\{([^}]+)\}', text, re.M)
    if len(matches) != 3 or [int(index) for index, _ in matches] != [0, 1, 2]:
        raise ValueError(f'Expected exactly one complete force virial, found {len(matches)} rows')
    tensor = [[float(value) for value in row.split(',')] for _, row in matches]
    if any(len(row) != 3 or not all(math.isfinite(x) for x in row) for row in tensor):
        raise ValueError('Invalid force virial')
    return tensor


def tensor_difference(candidate, reference):
    delta = [[c - r for c, r in zip(crow, rrow)] for crow, rrow in zip(candidate, reference)]
    ref_norm = math.sqrt(sum(v * v for row in reference for v in row))
    return {'difference_kj_mol': delta,
            'relative_frobenius': math.sqrt(sum(v * v for row in delta for v in row)) / ref_norm,
            'max_absolute_component_kj_mol': max(abs(v) for row in delta for v in row),
            'trace_difference_kj_mol': sum(delta[i][i] for i in range(3))}


def main(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    prior = json.loads((GATE / 'report.json').read_text())
    case = args.case
    name = 'double' if case.startswith('dp_') else ('stock' if case.startswith('stock_') else 'esp')
    if name == 'double':
        build = HOME / 'build/gromacs-2026.3-double-reference'
        runtime = engine(name, build / 'bin/gmx_d', build / 'lib', out)
    elif name == 'stock':
        build = HOME / 'opt/gromacs-2026.3-cuda'
        runtime = engine(name, build / 'bin/gmx', build / 'lib', out)
    else:
        build = HOME / 'fcrn-gpu-esp-candidate-20260923T1540'
        runtime = engine(name, build / 'gmx', build, out)
    gmx, env, metadata = runtime
    env['GMX_PRINT_LONGFORMAT'] = '1'
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'case': case,
              'quantity': 'Electrostatic force virial; no kinetic or constraint terms',
              'engine': metadata, 'script_sha256': sha(Path(__file__)),
              'provisional_relative_frobenius_threshold': 1e-4,
              'scope': 'CPU-only rerun, unchanged engine, -debug 1, GMX_PRINT_LONGFORMAT=1',
              'frames': {}}
    for frame in args.frames:
        work = out / frame
        work.mkdir()
        states = {}
        gro = SOURCE / (frame + '.gro')
        original = prior['cases'][case][frame]
        if sha(gro) != original['gro_sha256']:
            raise ValueError('Frame identity changed')
        for state in ('charged', 'neutral'):
            folder = work / state
            folder.mkdir()
            tpr = (GATE / 'charge-only-controls-v2' / case / 'zeroq.tpr'
                   if state == 'neutral' and name != 'esp'
                   else Path(original['states'][state]['tpr']))
            if state == 'charged' and sha(tpr) != original['states'][state]['tpr_sha256']:
                raise ValueError('TPR identity changed')
            prefix = folder / 'run'
            command = [gmx, 'mdrun', '-s', tpr, '-rerun', gro, '-deffnm', prefix,
                       '-ntmpi', '1', '-ntomp', '4', '-nb', 'cpu', '-pme', 'cpu',
                       '-bonded', 'cpu', '-update', 'cpu', '-pin', 'off', '-notunepme', '-debug', '1']
            run(command, env, folder, 'mdrun')
            if 'Finished mdrun' not in prefix.with_suffix('.log').read_text():
                raise ValueError('Incomplete rerun')
            debug_files = list(folder.glob('*.debug'))
            if len(debug_files) != 1:
                raise ValueError(f'Unexpected debug files: {debug_files}')
            debug = debug_files[0]
            tensor = read_virial(debug.read_text())
            xvg = folder / 'energy.xvg'
            run([gmx, 'energy', '-f', prefix.with_suffix('.edr'), '-o', xvg, '-dp'], env,
                folder, 'energy', ' '.join(map(str, range(1, 12))) + '\n0\n')
            states[state] = dict(read_energy(xvg.read_text()), force_virial_kj_mol=tensor,
                                 tpr_path=str(tpr), tpr_sha256=sha(tpr), debug_path=str(debug),
                                 debug_sha256=sha(debug), edr_sha256=sha(prefix.with_suffix('.edr')),
                                 command=[str(x) for x in command])
        tensor = [[c - n for c, n in zip(crow, nrow)] for crow, nrow in zip(
            states['charged']['force_virial_kj_mol'], states['neutral']['force_virial_kj_mol'])]
        report['frames'][frame] = dict(states=states, electrostatic_virial_kj_mol=tensor,
                                       gro_sha256=sha(gro), **electrostatic_energy(**states))
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps({'case': case, 'frame': frame, 'virial': tensor,
                          'energy': report['frames'][frame]['electrostatic_kj_mol']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('dp_p8_280', 'dp_p6_192', 'stock_p6_96', 'esp_p6_h015'), required=True)
    parser.add_argument('--frames', nargs='+', choices=('em', 'nvt_5k', 'nvt_50k'), default=['em', 'nvt_5k', 'nvt_50k'])
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
