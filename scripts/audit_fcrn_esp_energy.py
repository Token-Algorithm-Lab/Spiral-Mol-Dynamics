"""Read existing frozen-frame EDRs; no force evaluation or topology changes."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess

from validate_fcrn_esp_force_gate import sha


HOME = Path('/home/ubuntu')
GATE = HOME / 'fcrn-esp-force-gate-20260925'
TERMS = ('Bond', 'Angle', 'Proper Dih.', 'Per. Imp. Dih.', 'LJ-14',
         'Coulomb-14', 'LJ (SR)', 'Disper. corr.', 'Coulomb (SR)',
         'Coul. recip.', 'Potential')
CASES = ('dp_p8_560', 'dp_p8_280', 'dp_p6_192', 'stock_p6_96',
         'esp_p6_h012', 'esp_p6_h015', 'esp_p6_h018')
FRAMES = ('em', 'nvt_5k', 'nvt_50k')


def read_energy(text):
    legends, rows = {}, []
    for line in text.splitlines():
        match = re.match(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', line)
        if match:
            index = int(match[1])
            if index in legends:
                raise ValueError('Duplicate energy legend')
            legends[index] = match[2]
        if line.strip() and not line.lstrip().startswith(('#', '@')):
            rows.append([float(x) for x in line.split()])
    if len(rows) != 1 or tuple(legends.get(i) for i in range(11)) != TERMS:
        raise ValueError(f'Unexpected frame count or energy terms: {len(rows)}, {legends}')
    row = rows[0]
    if len(row) != 12 or not all(math.isfinite(x) for x in row):
        raise ValueError('Nonfinite energy or unexpected column count')
    return {'time_ps': row[0], 'terms_kj_mol': dict(zip(TERMS, row[1:]))}


def electrostatic_energy(charged, neutral):
    c, n = charged['terms_kj_mol'], neutral['terms_kj_mol']
    electro = ('Coulomb-14', 'Coulomb (SR)', 'Coul. recip.')
    differences = {key: c[key] - n[key] for key in TERMS}
    total = math.fsum(differences[key] for key in electro)
    return {'electrostatic_kj_mol': total,
            'potential_difference_kj_mol': differences['Potential'],
            'potential_minus_coulomb_sum_kj_mol': differences['Potential'] - total,
            'non_electrostatic_differences_kj_mol': {
                key: differences[key] for key in TERMS if key not in (*electro, 'Potential')},
            'neutral_coulomb_kj_mol': {key: n[key] for key in electro}}


def audit(out):
    out.mkdir(parents=True, exist_ok=False)
    build = HOME / 'build/gromacs-2026.3-double-reference'
    gmx = build / 'bin/gmx_d'
    env = {k: v for k, v in os.environ.items() if not k.startswith(('GMX_', 'SPIRAL_'))}
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               LD_LIBRARY_PATH=f'{build}/lib:{HOME}/envs/gromacs-2026-cuda/lib')
    report = {'created_utc': datetime.now(timezone.utc).isoformat(),
              'quantity': 'Coulomb-14 + Coulomb (SR) + Coul. recip.; charged minus charge-only control',
              'provisional_relative_energy_threshold': 1e-4,
              'threshold_note': 'Engineering screen, not a thermodynamic accuracy guarantee; no fitted offsets.',
              'energy_reader_sha256': sha(gmx),
              'energy_reader_library_sha256': sha(build / 'lib/libgromacs_d.so.11'),
              'force_authority_sha256': sha(GATE / 'charge-only-controls-v2/report.json'),
              'script_sha256': sha(Path(__file__)), 'cases': {}}
    for case in CASES:
        report['cases'][case] = {}
        for frame in (('em',) if case == 'dp_p8_560' else FRAMES):
            work = out / case / frame
            work.mkdir(parents=True)
            states = {}
            for state in ('charged', 'neutral'):
                root = (GATE / 'charge-only-controls-v2'
                        if state == 'neutral' and not case.startswith('esp_') else GATE)
                edr = root / case / frame / (state + '.edr')
                xvg = work / (state + '.xvg')
                command = [str(gmx), 'energy', '-f', str(edr), '-o', str(xvg), '-dp']
                with (work / (state + '.log')).open('w') as log:
                    subprocess.run(command, env=env, cwd=work, input=' '.join(map(str, range(1, 12))) + '\n0\n',
                                   text=True, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
                states[state] = dict(read_energy(xvg.read_text()), edr_path=str(edr),
                                     edr_sha256=sha(edr), xvg_sha256=sha(xvg), command=command)
            if states['charged']['time_ps'] != states['neutral']['time_ps']:
                raise ValueError('Charged/neutral time mismatch')
            report['cases'][case][frame] = dict(states=states, **electrostatic_energy(**states))
    for case, frames in report['cases'].items():
        for frame, item in frames.items():
            ref_case = 'dp_p8_560' if frame == 'em' else 'dp_p8_280'
            ref = report['cases'][ref_case][frame]['electrostatic_kj_mol']
            delta = item['electrostatic_kj_mol'] - ref
            item.update(reference_case=ref_case, difference_kj_mol=delta,
                        relative_difference=abs(delta / ref),
                        difference_kj_mol_per_atom=delta / 116766,
                        passes_provisional_energy_screen=abs(delta / ref) <= 1e-4)
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({case: {frame: {key: item[key] for key in (
        'electrostatic_kj_mol', 'difference_kj_mol', 'relative_difference',
        'potential_minus_coulomb_sum_kj_mol')} for frame, item in frames.items()}
        for case, frames in report['cases'].items()}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args().output.resolve())
