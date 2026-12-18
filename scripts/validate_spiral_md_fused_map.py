"""Compare fused and unfused resident ESP on identical frozen FcRn coordinates."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

from benchmark_spiral_md_fused_map import FUSED, HASHES, GRAPH, GRAPH_HASHES
from benchmark_spiral_md_v1008 import (
    EXPECTED, RUNTIME_LIBS, STOCK_TOP, assert_gpus_idle, run, sha, write_json,
)


ATOMS = 116766


def force_vector(path):
    rows = [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith(('#', '@'))]
    if len(rows) != 1:
        raise ValueError('Expected exactly one frozen force frame')
    values = [float(value) for value in rows[0][1:]]
    if len(values) != ATOMS * 3 or not all(map(math.isfinite, values)):
        raise ValueError('Invalid FcRn force vector')
    return values


def potential(path):
    rows = [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith(('#', '@'))]
    if len(rows) != 1 or len(rows[0]) != 2:
        raise ValueError('Expected one potential-energy value')
    return float(rows[0][1])


def one(mode, output, gmx, tpr, frame, gpu, energy_only):
    assert_gpus_idle()
    folder = output / mode
    folder.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('GMX_', 'SPIRAL_', 'OMP_', 'KMP_', 'GOMP_', 'MKL_'))}
    env.update(LD_LIBRARY_PATH=f'{FUSED}:{RUNTIME_LIBS}', GMXLIB=str(STOCK_TOP),
               CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', GMX_MAXBACKUP='-1',
               SPIRAL_GPU_NATIVE='1', SPIRAL_GPU_SHORT_RANGE='1',
               SPIRAL_GPU_FAST_WRAP='1', SPIRAL_MD_GPU_FULL_LIST='1',
               SPIRAL_GPU_MD_EXPERIMENT='1', SPIRAL_GPU_FCRN_EXPERIMENT='1',
               SPIRAL_GPU_NATIVE_DIR=str(folder), SPIRAL_GPU_AUDIT_DIR=str(folder))
    if mode == 'fused':
        env['SPIRAL_GPU_FUSED_MAP_WEIGHTS'] = '1'
    if mode == 'graph':
        env['SPIRAL_GPU_GRAPH_SPREAD'] = '1'
    command = [gmx, 'mdrun', '-s', tpr, '-rerun', frame,
               '-deffnm', folder / 'run', '-ntmpi', '1', '-ntomp', '1',
               '-nb', 'gpu', '-pme', 'gpu', '-bonded', 'cpu', '-update', 'cpu',
               '-pin', 'off', '-notunepme', '-debug', '1']
    row = {'mode': mode, 'command': list(map(str, command)),
           'environment': {key: value for key, value in env.items()
                           if key.startswith(('SPIRAL_', 'CUDA_')) or key in ('LD_LIBRARY_PATH', 'GMXLIB')}}
    output_text = run(command, env=env, cwd=folder, timeout=180)
    (folder / 'mdrun.log').write_text(output_text)
    if 'Finished mdrun' not in (folder / 'run.log').read_text() or 'LINCS WARNING' in output_text:
        raise RuntimeError('Frozen rerun failed or produced LINCS warning')
    for marker in ('SPIRAL CUDA short-range ESP', 'Spiral-MD GPU full list active',
                   'SPIRAL native fast-wrap enabled'):
        if marker not in output_text:
            raise RuntimeError('Missing resident runtime marker: ' + marker)
    if mode == 'graph' and ('SPIRAL resident spread/FFT CUDA graph captured' not in output_text or
                            'SPIRAL resident spread/FFT graph launches=1' not in output_text):
        raise RuntimeError('Frozen rerun did not use graph spread')
    receipt = json.loads((folder / 'native-1.json').read_text())
    if receipt.get('frame') != 1 or receipt.get('order') != 6 or receipt.get('mesh') != [72] * 3:
        raise RuntimeError('Unexpected frozen ESP receipt')
    energy_path = folder / 'energy.xvg'
    (folder / 'energy.log').write_text(run([gmx, 'energy', '-f', folder / 'run.edr',
                                            '-o', energy_path, '-dp'], env=env, cwd=folder,
                                           stdin='Potential\n\n'))
    row.update(potential_kj_mol=potential(energy_path),
               reciprocal_energy_kj_mol=receipt['energy'],
               reciprocal_virial_kj_mol=receipt['reciprocal_virial'],
               energy_sha256=sha(energy_path), native_receipt_sha256=sha(folder / 'native-1.json'),
               mdrun_sha256=sha(folder / 'mdrun.log'))
    if not energy_only:
        force_path = folder / 'forces.xvg'
        (folder / 'forces.log').write_text(run([gmx, 'traj', '-s', tpr,
                                                '-f', folder / 'run.trr', '-of', force_path,
                                                '-fp'], env=env, cwd=folder, stdin='System\n'))
        row['force_sha256'] = sha(force_path)
    assert_gpus_idle()
    return row


def main(args):
    global FUSED, HASHES
    if args.second_mode == 'graph':
        FUSED, HASHES = GRAPH, GRAPH_HASHES
    gmx = args.root / 'runtime/bin/gmx'
    tpr = args.tpr.resolve() if args.tpr else args.root / 'data/esp-p6-72.tpr'
    frame = args.frame.resolve()
    expected_tpr = args.expected_tpr_sha256 if args.tpr else EXPECTED['data/esp-p6-72.tpr']
    if not expected_tpr or sha(gmx) != EXPECTED['runtime/bin/gmx'] or sha(tpr) != expected_tpr:
        raise RuntimeError('FcRn executable or TPR hash mismatch')
    if {name: sha(FUSED / name) for name in HASHES} != HASHES:
        raise RuntimeError('Fused candidate binary changed')
    if not frame.is_file():
        raise FileNotFoundError(frame)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'frame_sha256': sha(frame), 'tpr_sha256': sha(tpr),
              'gmx_sha256': sha(gmx), 'binary_sha256': HASHES,
              'gate': {'force_relative_l2': 1e-4, 'potential_relative': 1e-5,
                       'reciprocal_energy_abs_kj_mol': 0.1,
                       'reciprocal_virial_max_abs_kj_mol': 0.1},
              'script_sha256': sha(Path(__file__)),
              'modes': ['off', args.second_mode], 'rows': []}
    write_json(output / 'report.json', report)
    try:
        for mode in ('off', args.second_mode):
            row = one(mode, output, gmx, tpr, frame, args.gpu, args.energy_only)
            report['rows'].append(row)
            write_json(output / 'report.json', report)
        off, fused = report['rows']
        comparison = {
            'potential_difference_kj_mol': fused['potential_kj_mol'] - off['potential_kj_mol'],
            'potential_relative_difference': abs(fused['potential_kj_mol'] -
                                                 off['potential_kj_mol']) /
                                             abs(off['potential_kj_mol']),
            'reciprocal_energy_difference_kj_mol':
                fused['reciprocal_energy_kj_mol'] - off['reciprocal_energy_kj_mol'],
            'max_reciprocal_virial_difference_kj_mol': max(abs(x - y) for x, y in zip(
                off['reciprocal_virial_kj_mol'], fused['reciprocal_virial_kj_mol'])),
            'force_gate_available': not args.energy_only,
        }
        if not args.energy_only:
            a, b = (force_vector(output / mode / 'forces.xvg')
                    for mode in ('off', args.second_mode))
            squared = sum((x - y) ** 2 for x, y in zip(a, b))
            reference = sum(x * x for x in a)
            comparison.update(relative_l2_force=math.sqrt(squared / reference),
                              max_force_component_kj_mol_nm=max(abs(x - y) for x, y in zip(a, b)))
        comparison['energy_virial_passed'] = (
            comparison['potential_relative_difference'] <= 1e-5 and
            abs(comparison['reciprocal_energy_difference_kj_mol']) <= 0.1 and
            comparison['max_reciprocal_virial_difference_kj_mol'] <= 0.1)
        comparison['force_passed'] = (comparison.get('relative_l2_force', math.inf) <= 1e-4)
        comparison['passed'] = comparison['energy_virial_passed'] and comparison['force_passed']
        report['comparison'] = comparison
        if not comparison['energy_virial_passed']:
            raise RuntimeError('Frozen-frame energy/virial equivalence failed')
        if not args.energy_only and not comparison['force_passed']:
            raise RuntimeError('Frozen-frame force equivalence failed')
        report['status'] = 'complete'
        report['completed_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'report.json', report)
        print(json.dumps(comparison), flush=True)
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = repr(error)
        write_json(output / 'report.json', report)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--tpr', type=Path,
                        help='Derived force-output TPR; requires --expected-tpr-sha256')
    parser.add_argument('--expected-tpr-sha256')
    parser.add_argument('--frame', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--energy-only', action='store_true',
                        help='Record energy/virial equivalence without claiming a force gate')
    parser.add_argument('--second-mode', choices=('fused', 'graph', 'off_repeat'), default='fused',
                        help='Use off_repeat to measure same-mode GPU reduction noise')
    main(parser.parse_args())
