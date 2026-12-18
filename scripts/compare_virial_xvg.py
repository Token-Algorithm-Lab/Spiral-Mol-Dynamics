"""Compare the shared initial-frame total virial in ESP and CPU XVG files."""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/esp_gpu_native_lazy_scalars/virial-audit'
COMPONENTS = ('Vir-XX', 'Vir-XY', 'Vir-XZ', 'Vir-YX', 'Vir-YY',
              'Vir-YZ', 'Vir-ZX', 'Vir-ZY', 'Vir-ZZ')


def read_initial(path):
    rows = [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith(('#', '@'))]
    row = next((values for values in rows if float(values[0]) == 0.0), None)
    if row is None or len(row) != len(COMPONENTS) + 1:
        raise ValueError(f'{path} has no complete t=0 virial row')
    return [float(value) for value in row[1:]]


esp = read_initial(DATA / 'esp-virial.xvg')
cpu = read_initial(DATA / 'cpu-initial-virial.xvg')
diffs = [a - b for a, b in zip(esp, cpu)]
relative = [abs(delta) / abs(reference) for delta, reference in zip(diffs, cpu)]
max_abs = max(abs(value) for value in diffs)
max_rel = max(relative)
print(f'components={len(COMPONENTS)}')
print(f'max_abs_kj_mol={max_abs:.6f}')
print(f'max_component_relative={max_rel:.8%}')
for name, delta, rel in zip(COMPONENTS, diffs, relative):
    print(f'{name}: delta={delta:.6f} kJ/mol, relative={rel:.8%}')
assert math.isclose(max_abs, 6.876953, abs_tol=1e-5)
assert max_rel < 0.00054
