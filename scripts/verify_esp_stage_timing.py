"""Verify the bounded ESP stage-timing receipt and its correctness gates."""
import json
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence/esp_gpu_native_lazy_scalars/stage-timing'
report = json.loads((EVIDENCE / 'report.json').read_text())
run = next(item for item in report['runs'] if item['name'] == 'native-gpu-update-20')
receipt = json.loads((EVIDENCE / 'native-21.json').read_text())
timing = receipt['stage_timing']

assert report['gate'] == 2e-5
assert run['max_force'] < report['gate']
assert run['max_energy'] < report['gate']
assert run['force_path_counts']['device_force_steps'] == 19
assert run['force_path_counts']['host_force_steps'] == 2
assert run['force_path_counts']['scalar_steps'] == 2
assert timing['samples'] == 21
for key in ('spread_forward_ms_avg', 'solve_gather_force_ms_avg', 'host_wait_ms_avg'):
    assert math.isfinite(timing[key]) and timing[key] > 0
assert 'ERROR SUMMARY: 0 errors' in (EVIDENCE / 'memcheck.log').read_text()
for name in ('native_resident_hooks.h', 'test_native_resident.py'):
    source = ROOT / 'experiments/esp_cuda' / name
    expected = next(value for path, value in report['sha256'].items()
                    if Path(path).name == name)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, name

print(json.dumps({
    'verified': True,
    'frames': run['frames'],
    'max_force_error': run['max_force'],
    'max_energy_error': run['max_energy'],
    'stage_timing_ms_avg': timing,
    'memcheck': '0 errors',
}, indent=2))
