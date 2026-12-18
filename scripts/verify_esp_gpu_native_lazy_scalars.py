"""Verify the demand-driven native ESP evidence and local source identity."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

evidence = Path(sys.argv[1])
repo = Path(__file__).resolve().parents[1]
gate = json.loads((evidence / 'results-lazy-v2/report.json').read_text())
ab = json.loads((evidence / 'benchmark-lazy-scalars/report.json').read_text())
matched = json.loads((evidence / 'benchmark-matched-pme/report.json').read_text())

assert gate['memcheck_passed']
assert all(item['passed'] for item in gate['guards']) and len(gate['guards']) == 2
assert len(gate['runs']) == 3
for run in gate['runs']:
    assert run['max_force'] < gate['gate'] and run['max_energy'] < gate['gate']
    assert run['force_path_counts']['diagnostic_scalar_sync']
ordinary = next(run for run in gate['runs'] if run['name'] == 'native-gpu-update-20')
counts = ordinary['force_path_counts']
assert counts['scalar_steps'] == 2 and counts['force_only_steps'] == 19
assert counts['device_force_steps'] == 19 and counts['host_force_steps'] == 2
memcheck = (evidence / 'results-lazy-v2/native-memcheck/stdout.log').read_text()
assert 'ERROR SUMMARY: 0 errors' in memcheck

assert len([row for row in ab['rows'] if row['variant'] == 'old']) == 5
assert len([row for row in ab['rows'] if row['variant'] == 'new']) == 5
assert ab['medians_ns_day'] == {'old': 40.039, 'new': 43.388}
assert round(ab['speedup_percent'], 2) == 8.36
assert len([row for row in matched['rows'] if row['variant'] == 'pme']) == 5
assert len([row for row in matched['rows'] if row['variant'] == 'esp']) == 5
assert matched['medians_ns_day'] == {'pme': 35.089, 'esp': 29.979}
assert round(matched['esp_relative_to_pme_percent'], 2) == -14.56

source_hashes = {
    'reciprocal.cu': 'experiments/esp_cuda/reciprocal.cu',
    'resident_solver_impl.cuh': 'experiments/esp_cuda/resident_solver_impl.cuh',
    'resident_solver.h': 'experiments/esp_cuda/resident_solver.h',
    'native_resident_hooks.h': 'experiments/esp_cuda/native_resident_hooks.h',
    'build_native_resident.py': 'experiments/esp_cuda/build_native_resident.py',
    'benchmark_native_resident_lazy.py': 'experiments/esp_cuda/benchmark_native_resident_lazy.py',
    'benchmark_native_pme_matched.py': 'experiments/esp_cuda/benchmark_native_pme_matched.py',
}
expected = {}
for report in (gate, ab, matched):
    for path, digest in report.get('sha256', {}).items():
        expected[Path(path).name] = digest
for name, relative in source_hashes.items():
    if name == 'native_resident_hooks.h':
        # The sealed performance runs predate diagnostic timing; verify their exact hook
        # from the immutable evidence archive, not the newer working-tree variant.
        with tarfile.open(evidence / 'lazy-scalar-evidence.tar.gz') as archive:
            member = next(item for item in archive.getmembers()
                          if item.name == 'native_resident_hooks.h')
            digest = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
    else:
        digest = hashlib.sha256((repo / relative).read_bytes()).hexdigest()
    assert expected[name] == digest, name

print(json.dumps({
    'verified': True,
    'force_only_steps_20': counts['force_only_steps'],
    'energy_virial_steps_20': counts['scalar_steps'],
    'max_force_error': ordinary['max_force'],
    'max_energy_error': ordinary['max_energy'],
    'lazy_scalar_speedup_percent': ab['speedup_percent'],
    'matched_native_pme_gap_percent': matched['esp_relative_to_pme_percent'],
    'source_hashes_verified': len(source_hashes),
}, indent=2))
