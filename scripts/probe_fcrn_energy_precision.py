"""Three bounded reruns to separate energy precision from electrostatic split."""
import argparse
import json
from pathlib import Path

from audit_fcrn_esp_energy import read_energy
from validate_fcrn_esp_force_gate import HOME, SOURCE, engine, run, sha


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    gate = HOME / 'fcrn-esp-force-gate-20260925'
    prior = json.loads((gate / 'report.json').read_text())
    energies = json.loads((HOME / 'fcrn-esp-energy-gate-20260925/report.json').read_text())
    specs = [
        ('stock_double_4', 'stock_p6_96', 'double', HOME / 'build/gromacs-2026.3-double-reference', 4),
        ('stock_mixed_1', 'stock_p6_96', 'stock', HOME / 'opt/gromacs-2026.3-cuda', 1),
        ('esp_mixed_1', 'esp_p6_h015', 'esp', HOME / 'fcrn-gpu-esp-candidate-20260923T1540', 1),
    ]
    report = {'scope': 'Same charged TPR and 100 ps GRO; no fitted energy offsets',
              'script_sha256': sha(Path(__file__)), 'cases': {}}
    frame = 'nvt_50k'
    for name, case, kind, build, threads in specs:
        folder = out / name
        folder.mkdir()
        gmx = build / ('gmx' if kind == 'esp' else 'bin/gmx_d' if kind == 'double' else 'bin/gmx')
        gmx, env, metadata = engine(kind, gmx, build if kind == 'esp' else build / 'lib', folder)
        env['OMP_NUM_THREADS'] = str(threads)
        metadata['environment']['OMP_NUM_THREADS'] = str(threads)
        tpr_info = prior['cases'][case][frame]['states']['charged']
        tpr, gro = Path(tpr_info['tpr']), SOURCE / (frame + '.gro')
        if sha(tpr) != tpr_info['tpr_sha256'] or sha(gro) != prior['cases'][case][frame]['gro_sha256']:
            raise ValueError('Input identity changed')
        prefix = folder / 'run'
        command = [gmx, 'mdrun', '-s', tpr, '-rerun', gro, '-deffnm', prefix,
                   '-ntmpi', '1', '-ntomp', str(threads), '-nb', 'cpu', '-pme', 'cpu',
                   '-bonded', 'cpu', '-update', 'cpu', '-pin', 'off', '-notunepme']
        run(command, env, folder, 'mdrun')
        if 'Finished mdrun' not in prefix.with_suffix('.log').read_text():
            raise ValueError('Incomplete precision probe')
        xvg = folder / 'energy.xvg'
        run([gmx, 'energy', '-f', prefix.with_suffix('.edr'), '-o', xvg, '-dp'], env,
            folder, 'energy', ' '.join(map(str, range(1, 12))) + '\n0\n')
        item = read_energy(xvg.read_text())
        total = sum(item['terms_kj_mol'][key] for key in ('Coulomb-14', 'Coulomb (SR)', 'Coul. recip.'))
        old = energies['cases'][case][frame]['electrostatic_kj_mol']
        ref = energies['cases']['dp_p8_280'][frame]['electrostatic_kj_mol']
        report['cases'][name] = dict(item, electrostatic_kj_mol=total,
                                     difference_from_dense_reference_kj_mol=total - ref,
                                     difference_from_mixed_4_threads_kj_mol=total - old,
                                     engine=metadata, threads=threads, tpr_sha256=sha(tpr),
                                     gro_sha256=sha(gro), edr_sha256=sha(prefix.with_suffix('.edr')),
                                     command=[str(x) for x in command])
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps({name: {'energy': total, 'dense_difference': total - ref,
                                'mixed4_difference': total - old}}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output.resolve())
