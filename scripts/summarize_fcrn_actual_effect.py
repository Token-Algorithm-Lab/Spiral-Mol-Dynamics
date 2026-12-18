"""Recompute FcRn throughput and thermodynamic QC from archived measurements."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def energy_rows(text):
    legends = dict(re.findall(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', text))
    if legends != {'0': 'Potential', '1': 'Total Energy', '2': 'Temperature'}:
        raise ValueError('Unexpected energy columns')
    rows = [[float(x) for x in line.split()] for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith(('#', '@'))]
    if len(rows) != 51 or any(len(r) != 4 or not all(map(math.isfinite, r)) for r in rows):
        raise ValueError('Expected 51 finite energy samples')
    if any(not math.isclose(r[0], i * 0.2, abs_tol=1e-8) for i, r in enumerate(rows)):
        raise ValueError('Expected samples every 0.2 ps from 0 to 10 ps')
    return rows


def main(root, output):
    manifest_path = root / 'evidence-three-pairs/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    verified = {}

    def checked(name):
        path = root / name
        expected = manifest[name]
        if not expected['included'] or sha(path) != expected['sha256']:
            raise ValueError('Archive identity mismatch: ' + name)
        verified[name] = sha(path)
        return path.read_text()

    prior = json.loads(checked('timing/report.json'))
    expected_order = [(p, v) for p, order in enumerate(prior['plan']['orders']) for v in order]
    actual_order = [(r['pair'], r['variant']) for r in prior['rows']]
    if len(actual_order) != 6 or actual_order != expected_order[:6]:
        raise ValueError('Expected the three complete preplanned pairs')
    records = []
    for run in prior['rows']:
        stem = f"timing/pair{run['pair']}-{run['variant']}"
        rows = energy_rows(checked(stem + '/energy.xvg'))
        log = checked(stem + '/run.log')
        for key, value in [('dt', '0.002'), ('tcoupl', 'No'), ('pcoupl', 'No'),
                           ('nstxout', '0'), ('nstxout-compressed', '0')]:
            if not re.search(r'^\s*' + key + r'\s*=\s*' + re.escape(value) + r'\s*$', log, re.M):
                raise ValueError('Unexpected run setting: ' + key)
        if 'Finished mdrun' not in log or 'LINCS WARNING' in log:
            raise ValueError('Incomplete run or constraint warning')
        start, first, end = rows[0], rows[1], rows[-1]
        delta = end[2] - start[2]
        early = first[2] - start[2]
        records.append({
            'pair': run['pair'], 'variant': run['variant'], 'ns_day': run['ns_day'],
            'temperature_K_at_0_0p2_10ps': [r[3] for r in (start, first, end)],
            'temperature_K_range': [min(r[3] for r in rows), max(r[3] for r in rows)],
            'total_energy_delta_0_to_10ps_kj_mol': delta,
            'total_energy_delta_0_to_0p2ps_kj_mol': early,
            'initial_fraction_of_net_energy_change': early / delta if delta else None,
            'total_energy_delta_0p2_to_10ps_kj_mol': end[2] - first[2],
            'potential_delta_0_to_0p2ps_kj_mol': first[1] - start[1],
            'inferred_kinetic_delta_0_to_0p2ps_kj_mol':
                (first[2] - first[1]) - (start[2] - start[1]),
            'energy_samples': rows,
        })
    medians = {v: statistics.median(r['ns_day'] for r in records if r['variant'] == v)
               for v in ('stock', 'esp')}
    result = {
        'scope': 'Secondary analysis of existing FcRn 6C97 AB / 116766-atom measurements; no new MD',
        'analysis_complete': True, 'benchmark_complete': False,
        'planned_pairs': len(prior['plan']['orders']), 'completed_pairs': 3,
        'source_manifest_sha256': sha(manifest_path), 'verified_source_sha256': verified,
        'analysis_script_sha256': sha(Path(__file__)),
        'energy_columns': ['time_ps', 'potential_kj_mol', 'total_energy_kj_mol', 'temperature_K'],
        'medians_ns_day': medians,
        'throughput_gain_percent': 100 * (medians['esp'] / medians['stock'] - 1),
        'same_length_time_reduction_percent': 100 * (1 - medians['stock'] / medians['esp']),
        'runs': records,
        'interpretation': [
            'One V100 and one pinned CPU thread; three paired engineering repeats, not independent sampling replicas',
            'Same frozen-frame accuracy threshold, but different meshes and cross-version/SIMD engines',
            'No thermostat/barostat; shared large initial transient does not certify either engine for production',
            'Initial energy change is not a steady-state energy-drift estimate',
            'No continuous coordinates: no pocket opening probabilities, RMSF or hydration kinetics can be measured',
            'Root cause and equilibrated-state behavior require a separate controlled validation',
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('runs', 'verified_source_sha256')}, indent=2))
    for row in records:
        print(json.dumps({k: v for k, v in row.items() if k != 'energy_samples'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.evidence.resolve(), args.output.resolve())
