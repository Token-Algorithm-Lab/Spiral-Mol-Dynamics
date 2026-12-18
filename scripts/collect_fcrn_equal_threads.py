"""Freeze the equal-thread replay and resource diagnostics without altering old evidence."""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import tarfile

from collect_fcrn_equal_accuracy import digest


def main(root, out, allow_interrupted=False):
    timing_path = root / 'timing/report.json'
    timing = json.loads(timing_path.read_text())
    interrupted = not timing.get('complete', False)
    expected = [(p, v) for p, order in enumerate(timing['plan']['orders']) for v in order]
    actual = [(row['pair'], row['variant']) for row in timing['rows']]
    if interrupted:
        if not allow_interrupted or len(actual) != 6 or actual != expected[:6]:
            raise ValueError('Interrupted archive requires exactly three complete ordered pairs')
    elif len(actual) != 8 or actual != expected:
        raise ValueError('Four complete pairs required')
    prior = Path(timing['prior_report'])
    if digest(prior) != timing['prior_report_sha256']:
        raise ValueError('Prior evidence changed')
    for records in (timing['engine_sha256'], timing['accuracy_authority_sha256']):
        for path, expected in records.items():
            if digest(Path(path)) != expected: raise ValueError('Identity changed: ' + path)
    sources = [root / 'benchmark_fcrn_equal_threads.py', root / 'benchmark_fcrn_equal_threads.initial.py']
    matching = [p for p in sources if p.exists() and digest(p) == timing['script_sha256']]
    if len(matching) != 1:
        raise ValueError('Executed script changed')
    cpu = timing['plan']['cpu_affinity']
    if len(cpu) != 1 or timing['plan']['ntomp'] != 1: raise ValueError('Unequal CPU plan')
    rows = timing['rows']
    for row in rows:
        folder = root / 'timing' / f"pair{row['pair']}-{row['variant']}"
        if digest(folder / 'run.log') != row['run_log_sha256']: raise ValueError('Run log changed')
        command = row['command']
        if command[:3] != ['taskset', '-c', str(cpu[0])] or command[command.index('-ntomp')+1] != '1':
            raise ValueError('Unequal CPU command')
        tpr = Path(command[command.index('-s')+1])
        if digest(tpr) != row['tpr_sha256']: raise ValueError('Timing input changed')
        samples = json.loads((folder / 'scheduler-samples.json').read_text())
        if len(samples) != row['affinity_samples'] or any(s['affinity'] != str(cpu[0]) for s in samples):
            raise ValueError('Incomplete affinity record')
    out.mkdir(parents=True, exist_ok=False)
    authority = out / 'authority'; authority.mkdir()
    for name, path in [('prior-benchmark.json', prior), *[(f'accuracy-{i}.json', Path(path))
                         for i, path in enumerate(timing['accuracy_authority_sha256'])]]:
        shutil.copyfile(path, authority / name)
    medians = {v: statistics.median(r['ns_day'] for r in rows if r['variant'] == v) for v in ('stock', 'esp')}
    ratios = [next(r['ns_day'] for r in rows if r['pair'] == p and r['variant'] == 'esp') /
              next(r['ns_day'] for r in rows if r['pair'] == p and r['variant'] == 'stock') for p in range(len(rows)//2)]
    summary = {key: timing[key] for key in ('scope', 'plan', 'limitations', 'engine_sha256')}
    summary.update(status='interrupted' if interrupted else 'complete',
                   planned_pairs=4, completed_pairs=len(rows)//2, executed_source=str(matching[0]),
                   medians_ns_day=medians, paired_ratios=ratios, median_paired_ratio=statistics.median(ratios),
                   ratio_of_medians=medians['esp']/medians['stock'])
    if interrupted:
        summary['limitations'].append('Fourth preplanned pair not run: SSH disconnect followed by three failed quiet-core checks; statistics describe only three completed pairs')
    summary['ranges_ns_day'] = {v: [min(r['ns_day'] for r in rows if r['variant'] == v),
                                   max(r['ns_day'] for r in rows if r['variant'] == v)] for v in ('stock', 'esp')}
    summary['rows'] = [{key: r[key] for key in ('pair', 'variant', 'ns_day', 'gromacs_wall_seconds',
                        'process_wall_seconds', 'activity', 'sampled_main_scheduler', 'affinity_samples',
                        'cpu_busy_percent', 'energy_first_last', 'conserved_drift_kj_mol_ps_atom')} for r in rows]
    summary['median_activities_seconds'] = {v: {name: statistics.median(r['activity'][name]['wall_seconds']
                    for r in rows if r['variant'] == v) for name in rows[0]['activity']} for v in ('stock', 'esp')}
    summary['authority_sha256'] = {str(timing_path): digest(timing_path), **timing['accuracy_authority_sha256'],
                                   str(prior): digest(prior)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    files = [p for p in root.rglob('*') if p.is_file() and out not in p.parents and '__pycache__' not in p.parts]
    files += list(authority.iterdir()) + [out / 'summary.json']
    def compact(path):
        return path.suffix in ('.json', '.log', '.txt', '.py') or path.name == 'energy.xvg'
    manifest = {str(p.relative_to(root)): {'sha256': digest(p), 'bytes': p.stat().st_size, 'included': compact(p)} for p in files}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    archive = out / 'compact.tar.gz'
    with tarfile.open(archive, 'x:gz') as tar:
        for p in [*files, out / 'manifest.json']:
            if compact(p): tar.add(p, arcname=str(p.relative_to(root)))
    print(json.dumps({'archive': str(archive), 'bytes': archive.stat().st_size, 'sha256': digest(archive),
                      'medians_ns_day': summary['medians_ns_day'], 'paired_ratios': summary['paired_ratios']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-interrupted', action='store_true')
    args = parser.parse_args()
    main(args.root.resolve(), args.output.resolve(), args.allow_interrupted)
