"""Separate ESP-vs-PME reciprocal and non-reciprocal electrostatic force errors."""
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/esp_accuracy_screen/reciprocal_components'
RAW = DATA / 'pme/raw'
PME = RAW / 'fcrn-stock-pme-trace-20260925-v2'
ESP = DATA / 'esp'
ESP_TRACE = ESP / 'matched-trace' / 'charged'
EM = RAW / 'Spiral-Mol-Dynamics-smoke/artifacts/fcrn_gromacs/native_6c97_ab_gmx/em.gro'
OUT = DATA / 'component-decomposition.json'
NATOMS = 116766


def load_xvg(path):
    rows = [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith(('#', '@'))]
    if len(rows) != 1 or len(rows[0]) != 1 + 3 * NATOMS:
        raise ValueError(f'Expected one {NATOMS}-atom force frame in {path}; got {len(rows)} rows')
    values = [float(value) for value in rows[0][1:]]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f'Non-finite force values in {path}')
    return values


def atom_key(xyz, box):
    return tuple(int(round(float(xyz[axis]) * 1000)) % box[axis] for axis in range(3))


def read_gro_keys(path):
    lines = path.read_text().splitlines()
    if int(lines[1]) != NATOMS:
        raise ValueError('Unexpected atom count in frozen GRO')
    box = tuple(int(round(float(value) * 1000)) for value in lines[-1].split()[:3])
    coords = [[float(line[a:b]) for a, b in ((20, 28), (28, 36), (36, 44))]
              for line in lines[2:2 + NATOMS]]
    keys = [atom_key(xyz, box) for xyz in coords]
    if len(set(keys)) != NATOMS:
        raise ValueError('Frozen GRO coordinates are not unique at 0.001 nm')
    return keys, box, coords


def traced_reciprocal(folder, gro_keys, box, gro_coords):
    atom_rows = [[float(value) for value in line.split()]
                 for line in (folder / 'atoms.txt').read_text().splitlines()]
    after_rows = [[float(value) for value in line.split()]
                  for line in (folder / 'forces-after.txt').read_text().splitlines()]
    if len(atom_rows) != NATOMS or len(after_rows) != NATOMS:
        raise ValueError(f'Trace atom count mismatch in {folder}')
    index = {key: i for i, key in enumerate(gro_keys)}
    result = [0.0] * (3 * NATOMS)
    seen = set()
    for atom, after in zip(atom_rows, after_rows):
        key = atom_key(atom[10:13], box)
        canonical = index.get(key)
        if canonical is None:
            nearby = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        neighbor = ((key[0] + dx) % box[0], (key[1] + dy) % box[1],
                                    (key[2] + dz) % box[2])
                        candidate = index.get(neighbor)
                        if candidate is not None:
                            delta = [abs(atom[10 + axis] - gro_coords[candidate][axis])
                                     for axis in range(3)]
                            nearby.append((sum(value * value for value in delta), candidate))
            if not nearby:
                raise ValueError(f'No GRO coordinate match in {folder}: {key}')
            nearby.sort()
            if len(nearby) > 1 and nearby[0][0] == nearby[1][0]:
                raise ValueError(f'Ambiguous nearby GRO match in {folder}: {key}')
            canonical = nearby[0][1]
            if nearby[0][0] > 3e-6:
                raise ValueError(f'Nearest GRO coordinate is too far in {folder}: {key}')
        if canonical in seen:
            raise ValueError(f'Duplicate trace coordinate mapping in {folder}: {key}')
        seen.add(canonical)
        for axis in range(3):
            result[3 * canonical + axis] = after[axis] - atom[7 + axis]
    if len(seen) != NATOMS:
        raise ValueError(f'Incomplete atom mapping in {folder}')
    return result


def subtract(a, b):
    return [x - y for x, y in zip(a, b)]


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def norm(values):
    return math.sqrt(sum(x * x for x in values))


def metrics(candidate, reference):
    delta = subtract(candidate, reference)
    atom = [math.sqrt(sum(delta[i + axis] ** 2 for axis in range(3)))
            for i in range(0, len(delta), 3)]
    ordered = sorted(atom)
    return {
        'relative_l2': norm(delta) / max(norm(reference), 1e-300),
        'rms_component_kj_mol_nm': norm(delta) / math.sqrt(len(delta)),
        'max_atom_norm_kj_mol_nm': ordered[-1],
        'p99_atom_norm_kj_mol_nm': ordered[int(0.99 * (len(ordered) - 1))],
    }


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    gro_keys, box, gro_coords = read_gro_keys(EM)
    esp_recip = traced_reciprocal(ESP_TRACE, gro_keys, box, gro_coords)
    pme_recip = traced_reciprocal(PME / 'charged/trace', gro_keys, box, gro_coords)
    esp_total = subtract(load_xvg(ESP / 'matched-trace/charged-total-forces.xvg'),
                         load_xvg(ESP / 'matched-trace/neutral-total-forces.xvg'))
    pme_total = subtract(load_xvg(PME / 'charged/total-forces.xvg'),
                         load_xvg(PME / 'neutral/total-forces.xvg'))
    esp_short = subtract(esp_total, esp_recip)
    pme_short = subtract(pme_total, pme_recip)
    total_delta = subtract(esp_total, pme_total)
    reciprocal_delta = subtract(esp_recip, pme_recip)
    short_delta = subtract(esp_short, pme_short)
    closure = subtract(total_delta, add(reciprocal_delta, short_delta))
    report = {
        'scope': 'one frozen FcRn frame; ESP 2026.0 p6/96^3 vs stock GROMACS 2026.3 PME p6/96^3',
        'coordinate_sha256': sha(EM),
        'force_component_convention': 'reciprocal=gathered PME force increment; short_range=charged-minus-neutral total electrostatic force minus reciprocal increment',
        'esp_parameters': {'pme_order': 6, 'grid': [96, 96, 96], 'ewald_rtol': 1e-5},
        'pme_parameters': {'pme_order': 6, 'grid': [96, 96, 96], 'ewald_rtol': 1e-5},
        'relative_l2_difference_vs_pme': {
            'total_electrostatic': metrics(esp_total, pme_total),
            'reciprocal_component': metrics(esp_recip, pme_recip),
            'nonreciprocal_component': metrics(esp_short, pme_short),
        },
        'difference_norms': {
            'total_electrostatic': norm(total_delta),
            'reciprocal': norm(reciprocal_delta),
            'nonreciprocal': norm(short_delta),
            'closure_residual': norm(closure),
            'reciprocal_fraction_of_total_delta': norm(reciprocal_delta) / max(norm(total_delta), 1e-300),
            'nonreciprocal_fraction_of_total_delta': norm(short_delta) / max(norm(total_delta), 1e-300),
            'reciprocal_nonreciprocal_delta_cosine': sum(x * y for x, y in zip(reciprocal_delta, short_delta)) /
                max(norm(reciprocal_delta) * norm(short_delta), 1e-300),
        },
        'sha256': {str(path.relative_to(ROOT)): sha(path) for path in (
            EM, ESP_TRACE / 'atoms.txt', ESP_TRACE / 'forces-after.txt',
            ESP / 'matched-trace/charged-total-forces.xvg',
            ESP / 'matched-trace/neutral-total-forces.xvg',
            PME / 'charged/trace/atoms.txt', PME / 'charged/trace/forces-after.txt',
            PME / 'charged/total-forces.xvg', PME / 'neutral/total-forces.xvg')},
        'limitations': ['single frame', 'ESP and PME are different GROMACS revisions',
                        'nonreciprocal residual includes any cross-version real-space and correction differences',
                        'same ewald_rtol is not equal-accuracy calibration'],
    }
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr)
        raise
