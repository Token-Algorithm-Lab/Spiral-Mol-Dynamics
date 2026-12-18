"""Hash-close the bounded PME screen and paired ESP benchmark evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from validate_fcrn_native_p6 import run


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main(root, out):
    build = root / 'esp-native-p6-benchmark-20260925'
    timing = json.loads((build / 'timing-v2/report.json').read_text())
    validation = json.loads((build / 'validation/report.json').read_text())
    screens = [root / 'pme-matched-screen-20260925', root / 'pme-matched-extension-20260925']
    reports = [json.loads((p / 'results/report.json').read_text()) for p in screens]
    if not timing.get('complete') or len(timing['pairs']) != 6 or len(timing['guards']) != 2:
        raise ValueError('Incomplete benchmark')
    if not all(r.get('complete') for r in reports): raise ValueError('Incomplete screens')
    if timing['screen_sha256'] != digest(screens[1] / 'results/report.json'):
        raise ValueError('Screen authority changed')
    if timing['esp_validation_sha256'] != digest(build / 'validation/report.json'):
        raise ValueError('ESP gate changed')
    for receipt in (timing['sha256'], validation['sha256'], *(r['engine_sha256'] for r in reports)):
        for path, expected in receipt.items():
            if digest(Path(path)) != expected: raise ValueError('Engine identity changed: ' + path)
    out.mkdir(parents=True, exist_ok=False)
    run(['g++', '-std=c++17', '-O2', build / 'test_native_resident_config.cpp', '-o', out / 'test_config'],
        None, out, 'compile-config-test')
    unit = run([out / 'test_config'], None, out, 'config-test')
    screen_summary = {}
    for report in reports:
        for name, case in report['cases'].items():
            frames = list(case['frames'].values())
            screen_summary[name] = dict(passed=case['passed'], evaluated_frames=len(frames),
                max_force={g: max(f['force']['groups'][g]['relative_l2'] for f in frames)
                           for g in frames[0]['force']['groups']},
                max_energy=max(f['energy']['relative_difference'] for f in frames),
                max_virial=max(f['virial']['relative_frobenius'] for f in frames))
    report = {'scope': timing['scope'], 'screen': screen_summary,
        'esp_max_force': {g: max(f['force']['groups'][g]['relative_l2'] for f in validation['frames'].values())
                          for g in next(iter(validation['frames'].values()))['force']['groups']},
        'esp_max_energy': max(f['energy']['relative_difference'] for f in validation['frames'].values()),
        'esp_max_virial': max(f['virial']['relative_frobenius'] for f in validation['frames'].values()),
        'selected_stock': timing['selected_stock'], 'medians_ns_day': timing['medians_ns_day'],
        'ranges_ns_day': {v: [min(r['ns_day'] for r in timing['pairs'] if r['variant'] == v),
                             max(r['ns_day'] for r in timing['pairs'] if r['variant'] == v)] for v in ('stock', 'esp')},
        'paired_ratios': timing['paired_esp_stock_ratios'], 'median_ratio': timing['median_ratio'],
        'runs': [{k: r[k] for k in ('label', 'variant', 'threads', 'ns_day', 'gromacs_wall_seconds', 'process_wall_seconds', 'energy_trace')}
                 for r in timing['pairs']],
        'negative_tests': timing['guards'], 'config_test': unit.strip(), 'limitations': timing['limitations'],
        'engine_sha256': timing['sha256'],
        'authority_sha256': {str(p): digest(p) for p in [build / 'timing-v2/report.json', build / 'validation/report.json',
                              *(s / 'results/report.json' for s in screens)]}}
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    files = [p for folder in [build, *screens] for p in folder.rglob('*') if p.is_file()
             and out not in p.parents and '__pycache__' not in p.parts]
    compact = lambda p: p.suffix in ('.json', '.log', '.txt', '.patch', '.py', '.cpp', '.h', '.cuh', '.cu', '.debug', '.rsp') or p.name == 'energy.xvg'
    manifest = {str(p.relative_to(root)): {'sha256': digest(p), 'bytes': p.stat().st_size, 'included': compact(p)} for p in files}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    archive = out / 'compact.tar.gz'
    with tarfile.open(archive, 'x:gz') as tar:
        for p in [out / 'report.json', out / 'manifest.json', out / 'config-test.log', out / 'compile-config-test.log', *files]:
            if compact(p): tar.add(p, arcname=str(p.relative_to(root)))
    print(json.dumps({'archive': str(archive), 'sha256': digest(archive), 'bytes': archive.stat().st_size,
                      'medians_ns_day': report['medians_ns_day'], 'paired_ratios': report['paired_ratios']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/home/ubuntu/spiral-esp-audit'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.root.resolve(), args.output.resolve())
