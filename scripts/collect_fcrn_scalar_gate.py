"""Close input identity, compare virials, and bundle bounded scalar diagnostics."""
import argparse
import json
import math
import os
from pathlib import Path
import tarfile

from audit_fcrn_esp_virial import tensor_difference
from validate_fcrn_esp_force_gate import HOME, sha, run
from scan_fcrn_esp_accuracy import forces, metrics


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    gate = HOME / 'fcrn-esp-force-gate-20260925'
    prior = json.loads((gate / 'report.json').read_text())
    control = json.loads((gate / 'charge-only-controls-v2/report.json').read_text())
    roots = [HOME / name for name in ('fcrn-esp-energy-gate-20260925',
                                    'fcrn-esp-virial-gate-20260925', 'fcrn-energy-precision-probe-20260925')]
    energies = json.loads((roots[0] / 'report.json').read_text())
    cases = ('dp_p8_280', 'dp_p6_192', 'stock_p6_96', 'esp_p6_h015')
    virials = {case: json.loads((roots[1] / case / 'report.json').read_text()) for case in cases}
    report = {'force_authority_sha256': sha(gate / 'charge-only-controls-v2/report.json'),
              'energy_report_sha256': sha(roots[0] / 'report.json'),
              'virial_report_sha256': {case: sha(roots[1] / case / 'report.json') for case in cases},
              'precision_report': json.loads((roots[2] / 'report.json').read_text()),
              'virial_reference': 'dp_p8_280 at every stored frame; dp_p6_192 cross-check',
              'energy_reference': 'dp_p8_560 at em, dp_p8_280 at thermal frames',
              'relative_virial_screen_threshold': 1e-4, 'comparisons': {},
              'limitations': ['CPU mixed precision ESP candidate, not the GPU implementation',
                              'three stored frames, not independent samples',
                              'no NVE conservation, barostat, trajectory or throughput certification',
                              'total scalar energy relative errors alone do not bound free energy errors',
                              'native resident GPU adapter still restricted to p4/96 cubed']}
    for case, data in virials.items():
        for frame, item in data['frames'].items():
            original = prior['cases'][case][frame]
            if item['gro_sha256'] != original['gro_sha256']:
                raise ValueError('Virial frame does not match force authority')
            for state, receipt in item['states'].items():
                expected = (control['controls'][case]['zeroq_tpr_sha256']
                            if state == 'neutral' and not case.startswith('esp_')
                            else original['states'][state]['tpr_sha256'])
                if receipt['tpr_sha256'] != expected:
                    raise ValueError('Virial TPR does not match charge-only force authority')
            old_energy = energies['cases'][case][frame]['electrostatic_kj_mol']
            if abs(item['electrostatic_kj_mol'] - old_energy) > 1e-8:
                raise ValueError('Debug rerun changed recorded electrostatic energy')
            ref = virials['dp_p8_280']['frames'][frame]['electrostatic_virial_kj_mol']
            tensor = item['electrostatic_virial_kj_mol']
            result = tensor_difference(tensor, ref)
            norm = math.sqrt(sum(v*v for row in tensor for v in row))
            result['relative_antisymmetric_part'] = math.sqrt(sum(
                ((tensor[i][j] - tensor[j][i]) / 2)**2 for i in range(3) for j in range(3))) / norm
            result['energy'] = {key: energies['cases'][case][frame][key] for key in (
                'electrostatic_kj_mol', 'difference_kj_mol', 'relative_difference')}
            report['comparisons'][case + '/' + frame] = result
    report['maximum_relative_virial'] = {
        case: max(v['relative_frobenius'] for k, v in report['comparisons'].items() if k.startswith(case + '/'))
        for case in cases}
    report['maximum_relative_energy'] = {
        case: max(v['relative_difference'] for v in energies['cases'][case].values()) for case in energies['cases']}
    for name, item in report['precision_report']['cases'].items():
        case = 'esp_p6_h015' if name.startswith('esp') else 'stock_p6_96'
        folder = roots[2] / name
        env = {k: v for k, v in os.environ.items() if not k.startswith(('GMX_', 'SPIRAL_'))}
        env.update(item['engine']['environment'])
        command = item['command']
        xvg = folder / 'charged-forces.xvg'
        run([command[0], 'traj', '-s', command[3], '-f', folder / 'run.trr', '-of', xvg, '-fp'],
            env, folder, 'force-extraction', 'System\n')
        baseline = gate / case / 'nvt_50k/charged-forces.xvg'
        if sha(baseline) != prior['cases'][case]['nvt_50k']['states']['charged']['force_sha256']:
            raise ValueError('Saved force identity changed')
        item['total_force_vs_same_tpr_mixed_4_threads'] = metrics(forces(xvg), forces(baseline))
        item['force_sha256'] = sha(xvg)
        item['baseline_force_sha256'] = sha(baseline)
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    sources = [HOME / name for name in ('audit_fcrn_esp_energy.py', 'audit_fcrn_esp_virial.py',
                                       'probe_fcrn_energy_precision.py', 'collect_fcrn_scalar_gate.py')]
    files = [path for root in roots for path in sorted(root.rglob('*')) if path.is_file()]
    files += sources
    manifest = {str(path): {'sha256': sha(path), 'bytes': path.stat().st_size} for path in files}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    archive = output / 'compact.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for path in [output / 'report.json', output / 'manifest.json', *files]:
            if path in sources or path.suffix in ('.json', '.xvg', '.log', '.txt', '.debug'):
                # Full trajectories remain remotely available and hash-closed.
                tar.add(path, arcname=str(path.relative_to(HOME)))
    print(json.dumps({'maximum_relative_virial': report['maximum_relative_virial'],
                      'maximum_relative_energy': report['maximum_relative_energy'],
                      'archive_sha256': sha(archive), 'archive_bytes': archive.stat().st_size}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output.resolve())
