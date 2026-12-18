"""Summarize five-target NBNXM grid occupancy before changing pair semantics."""

from array import array
import json
from pathlib import Path
import sys


TARGETS = ("1s3v", "3ptb", "1of6", "1hsg", "9nwy")


def read_ints(path: Path) -> list[int]:
    values = array("i")
    with path.open("rb") as stream:
        values.fromfile(stream, path.stat().st_size // values.itemsize)
    return list(values)


def quantile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def analyze(target: str, folder: Path) -> dict:
    metadata = json.loads((folder / "metadata.json").read_text())
    indices = read_ints(folder / "grid_atom_indices.bin")
    cells = int(metadata["num_cells"])
    atoms_per_cell = int(metadata["atoms_per_cell"])
    if len(indices) != cells * atoms_per_cell:
        raise ValueError(f"index length mismatch in {folder}")
    cell_counts = [
        sum(index >= 0 for index in indices[offset:offset + atoms_per_cell])
        for offset in range(0, len(indices), atoms_per_cell)
    ]
    occupied = [count for count in cell_counts if count]
    cluster_counts = [
        (count + 7) // 8 for count in cell_counts
    ]
    active_atoms = sum(cell_counts)
    total_slots = cells * atoms_per_cell
    return {
        "target": target,
        "num_atoms_metadata": int(metadata["num_atoms"]),
        "active_atoms": active_atoms,
        "num_cells": cells,
        "atoms_per_cell": atoms_per_cell,
        "total_slots": total_slots,
        "slot_occupancy": active_atoms / total_slots,
        "empty_slot_fraction": 1.0 - active_atoms / total_slots,
        "empty_cell_fraction": 1.0 - len(occupied) / cells,
        "occupied_cells": len(occupied),
        "atoms_per_occupied_cell": {
            "p10": quantile(occupied, 0.10),
            "median": quantile(occupied, 0.50),
            "p90": quantile(occupied, 0.90),
            "max": max(occupied),
        },
        "eight_atom_clusters": {
            "total_allocated": sum(cluster_counts),
            "active_atom_capacity": sum(cluster_counts) * 8,
            "padding_atoms": sum(cluster_counts) * 8 - active_atoms,
            "padding_fraction": (sum(cluster_counts) * 8 - active_atoms) / (sum(cluster_counts) * 8),
        },
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: analyze_nbnxm_grid_occupancy.py CAPTURE_ROOT")
    root = Path(sys.argv[1])
    rows = [analyze(target, root / target / "grid") for target in TARGETS]
    report = {
        "schema": "spiral-md.nbnxm-grid-occupancy/v1",
        "scope": "read-only NBNXM cell occupancy; not an effective pair-count census",
        "targets": rows,
    }
    output = root / "grid-occupancy-census.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
