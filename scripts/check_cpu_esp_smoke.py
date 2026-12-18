"""Check finite smoke outputs; this does not establish ESP force accuracy."""
import argparse
import json
import math
from pathlib import Path


def read_xvg(path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith(("#", "@")):
            continue
        row = [float(value) for value in line.split()]
        if not all(math.isfinite(value) for value in row):
            raise ValueError(f"Nonfinite output: {path}")
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty output: {path}")
    return rows


def check(directory):
    natoms = int((directory / "water.gro").read_text().splitlines()[1])
    forces = read_xvg(directory / "forces.xvg")
    thermo = read_xvg(directory / "thermo.xvg")
    if any(len(row) != 1 + 3 * natoms for row in forces):
        raise ValueError("Force dimensions do not match atom count")
    if len(forces) != 101 or not math.isclose(forces[-1][0], 0.2, abs_tol=1e-5):
        raise ValueError("Incomplete 100-step trajectory")
    if any(len(row) != 3 for row in thermo) or len(thermo) != 101:
        raise ValueError("Incomplete potential/temperature output")
    if any(not 100 <= row[2] <= 600 for row in thermo):
        raise ValueError("Gross temperature excursion outside smoke guard [100, 600] K")
    log = (directory / "mdrun.stdout").read_text()
    if "Fatal error" in log or "LINCS WARNING" in log:
        raise ValueError("Fatal error or constraint warning")
    return {"smoke_passed": True, "force_accuracy_validated": False,
            "atoms": natoms, "frames": len(forces), "end_time_ps": forces[-1][0],
            "potential_range_kj_mol": [min(row[1] for row in thermo), max(row[1] for row in thermo)],
            "temperature_range_K": [min(row[2] for row in thermo), max(row[2] for row in thermo)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = check(args.directory)
    (args.directory / "smoke-check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
