"""Compare two GROMACS .gro final states with their printed precision."""

import argparse
import json
import math
from pathlib import Path


def read_gro(path):
    lines = path.read_text().splitlines()
    count = int(lines[1].strip())
    if len(lines) != count + 3:
        raise ValueError(f"Unexpected GRO line count in {path}")
    atoms = []
    for line in lines[2 : count + 2]:
        identity = line[:20]
        coordinates = tuple(float(line[i : i + 8]) for i in (20, 28, 36))
        velocity = tuple(float(line[i : i + 8]) for i in (44, 52, 60)) if len(line) >= 68 else None
        atoms.append((identity, coordinates, velocity))
    box = tuple(float(value) for value in lines[-1].split())
    return atoms, box


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    candidate, candidate_box = read_gro(args.candidate)
    control, control_box = read_gro(args.control)
    if len(candidate) != len(control):
        raise ValueError("Atom counts differ")
    if any(a[0] != b[0] for a, b in zip(candidate, control)):
        raise ValueError("Atom order or identity differs")
    distances = [math.dist(a[1], b[1]) for a, b in zip(candidate, control)]
    velocity_distances = [
        math.dist(a[2], b[2]) for a, b in zip(candidate, control) if a[2] is not None and b[2] is not None
    ]
    print(
        json.dumps(
            {
                "atoms": len(candidate),
                "coordinate_rms_nm": math.sqrt(sum(d * d for d in distances) / len(distances)),
                "coordinate_max_nm": max(distances),
                "coordinate_nonidentical_atoms": sum(d != 0 for d in distances),
                "velocity_rms_nm_per_ps": (
                    math.sqrt(sum(d * d for d in velocity_distances) / len(velocity_distances))
                    if velocity_distances else None
                ),
                "velocity_max_nm_per_ps": max(velocity_distances) if velocity_distances else None,
                "candidate_box_nm": candidate_box,
                "control_box_nm": control_box,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
