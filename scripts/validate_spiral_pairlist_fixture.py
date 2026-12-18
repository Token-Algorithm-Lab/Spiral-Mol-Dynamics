"""Check a captured GROMACS Hierarchical8x8x8 GPU pair-list fixture."""
import argparse
import json
from pathlib import Path
import struct


SCI = struct.Struct("<4i")
PACKED_J = struct.Struct("<4iIiIi")
EXCLUSION = struct.Struct("<32I")


def rows(folder, name, expected_count, entry):
    data = (folder / name).read_bytes()
    expected_bytes = expected_count * entry.size
    if len(data) != expected_bytes:
        raise ValueError(f"{name}: {len(data)} bytes, expected {expected_bytes}")
    return list(entry.iter_unpack(data))


def validate(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    if meta["format"] != "spiral-md-gromacs-gpu-pairlist-v1":
        raise ValueError("Unknown fixture format")
    for key, entry in (("sci", SCI), ("cj_packed", PACKED_J), ("exclusion", EXCLUSION)):
        if meta[f"{key}_bytes_per_entry"] != entry.size:
            raise ValueError(f"{key} ABI size mismatch")
    sci = rows(folder, "sci.bin", meta["sci_count"], SCI)
    packed = rows(folder, "cj_packed.bin", meta["cj_packed_count"], PACKED_J)
    exclusions = rows(folder, "exclusions.bin", meta["exclusion_count"], EXCLUSION)
    if not sci or not packed or not exclusions:
        raise ValueError("Empty FcRn pair-list fixture")
    for index, (supercluster, shift, begin, end) in enumerate(sci):
        if supercluster < 0 or not 0 <= begin <= end <= len(packed):
            raise ValueError(f"Invalid sci[{index}]: {(supercluster, shift, begin, end)}")
    for index, record in enumerate(packed):
        for exclusion_index in (record[5], record[7]):
            if not 0 <= exclusion_index < len(exclusions):
                raise ValueError(f"Invalid exclusion index in cjPacked[{index}]")
    if any(mask != 0xFFFFFFFF for mask in exclusions[0]):
        raise ValueError("Exclusion slot 0 must contain the full interaction mask")
    return {
        "status": "valid",
        "fixture": str(folder),
        "cluster_geometry": [meta["na_ci"], meta["na_cj"], meta["na_sc"]],
        "rlist_nm": meta["rlist_nm"],
        "sci_count": len(sci),
        "cj_packed_count": len(packed),
        "exclusion_count": len(exclusions),
        "referenced_packed_groups": sum(end - begin for _, _, begin, end in sci),
        "max_supercluster": max(row[0] for row in sci),
        "max_exclusion_index": max(max(row[5], row[7]) for row in packed),
        "nonempty_mask_groups": sum(bool(row[4] or row[6]) for row in packed),
        "negative_j_slots": sum(value < 0 for row in packed for value in row[:4]),
    }


def validate_grid(folder, pairlist):
    meta = json.loads((folder / "metadata.json").read_text())
    if meta["format"] != "spiral-md-gromacs-grid-input-v1":
        raise ValueError("Unknown grid input format")
    int32 = struct.Struct("<i")
    offsets = rows(folder, "exclusion_offsets.bin", meta["exclusion_lists"] + 1, int32)
    offset_values = [item[0] for item in offsets]
    if offset_values[0] != 0 or offset_values[-1] != meta["exclusion_values"]:
        raise ValueError("Exclusion offsets do not cover the element array")
    if any(right < left for left, right in zip(offset_values, offset_values[1:])):
        raise ValueError("Exclusion offsets are not monotonic")
    rows(folder, "exclusion_values.bin", meta["exclusion_values"], int32)
    columns = meta["num_columns"]
    cell_offsets = [item[0] for item in rows(folder, "cxy_ind.bin", columns + 2, int32)]
    if cell_offsets[0] != 0 or cell_offsets[columns] != meta["num_cells"]:
        raise ValueError("Column offsets do not cover the grid")
    if any(right < left for left, right in zip(cell_offsets, cell_offsets[1:])):
        raise ValueError("Column offsets are not monotonic")
    rows(folder, "cxy_na.bin", columns + 1, int32)
    atoms = meta["num_atoms"]
    rows(folder, "grid_atom_indices.bin", atoms, int32)
    rows(folder, "grid_cells.bin", meta["exclusion_lists"], int32)
    float32 = struct.Struct("<f")
    rows(folder, "reordered_x.bin", meta["reordered_x_count"], float32)
    if meta["reordered_x_count"] != atoms * meta["x_stride"]:
        raise ValueError("Reordered coordinate stride mismatch")
    clusters_per_cell = [item[0] for item in rows(
        folder, "clusters_per_cell.bin",
        (folder / "clusters_per_cell.bin").stat().st_size // int32.size, int32)]
    if len(clusters_per_cell) < meta["num_cells"]:
        raise ValueError("Incomplete cluster count array")
    if any(not 0 <= value <= 8 for value in clusters_per_cell[:meta["num_cells"]]):
        raise ValueError("Invalid GPU clusters per cell")
    if pairlist["max_supercluster"] >= meta["num_cells"]:
        raise ValueError("Pair-list supercluster exceeds grid")
    if (folder / "packed_bounding_boxes.bin").stat().st_size == 0:
        raise ValueError("Missing SIMD packed bounding boxes")
    return {"status": "valid", "num_real_atoms": meta["exclusion_lists"],
            "num_padded_atoms": atoms, "num_cells": meta["num_cells"],
            "num_columns": columns, "max_clusters_per_cell": max(clusters_per_cell),
            "exclusion_values": meta["exclusion_values"],
            "packed_bbox_bytes": (folder / "packed_bounding_boxes.bin").stat().st_size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--grid", type=Path)
    args = parser.parse_args()
    pairlist = validate(args.folder)
    result = {"pairlist": pairlist}
    if args.grid:
        result["grid"] = validate_grid(args.grid, pairlist)
    print(json.dumps(result, indent=2))
