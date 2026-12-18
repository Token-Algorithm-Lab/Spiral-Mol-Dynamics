"""Reconstruct frozen NBNXM geometry masks without changing the force path."""

import json
from pathlib import Path
import struct


SCI = struct.Struct("<4i")
PACKED = struct.Struct("<4iIiIi")
FULL = 0xFFFFFFFF
TARGETS = ("1s3v", "3ptb", "1of6", "1hsg", "9nwy")


def records(path: Path, fmt: struct.Struct):
    data = path.read_bytes()
    if len(data) % fmt.size:
        raise ValueError(f"unaligned {path}")
    return list(fmt.iter_unpack(data))


def boxes(path: Path):
    values = struct.unpack("<" + "f" * (path.stat().st_size // 4), path.read_bytes())
    if len(values) % 24:
        raise ValueError(f"invalid packed bounding boxes: {path}")
    return values


def bound(values, cluster, axis, upper):
    group = cluster // 4
    lane = cluster % 4
    return values[group * 24 + (axis + (3 if upper else 0)) * 4 + lane]


def cluster_distance2(values, i_cluster, j_cluster, shift):
    distance2 = 0.0
    for axis in range(3):
        a = bound(values, j_cluster, axis, False) - bound(values, i_cluster, axis, True) - shift[axis]
        b = bound(values, i_cluster, axis, False) + shift[axis] - bound(values, j_cluster, axis, True)
        gap = max(0.0, a, b)
        distance2 += gap * gap
    return distance2


def geometry_mask(values, sci_row, packed_row, box, rlist2, warp):
    i_cell, shift_index, _, _ = sci_row
    sx = shift_index % 5 - 2
    sy = shift_index // 5 % 3 - 1
    sz = shift_index // 15 - 1
    shift = (sx * box[0], sy * box[1], sz * box[2])
    mask = 0
    for slot, j_cluster in enumerate(packed_row[:4]):
        for i_sub in range(8):
            if shift_index == 22 and j_cluster // 8 == i_cell and i_sub > j_cluster % 8:
                continue
            i_cluster = i_cell * 8 + i_sub
            if cluster_distance2(values, i_cluster, j_cluster, shift) < rlist2:
                mask |= 1 << (slot * 8 + i_sub)
    return mask


def analyze(target: str, root: Path) -> dict:
    grid = root / target / "grid"
    fixture = root / target / "fixture"
    grid_meta = json.loads((grid / "metadata.json").read_text())
    fixture_meta = json.loads((fixture / "metadata.json").read_text())
    sci = records(fixture / "sci.bin", SCI)
    packed = records(fixture / "cj_packed.bin", PACKED)
    values = boxes(grid / "packed_bounding_boxes.bin")
    box = tuple(float(grid_meta["box_nm"][axis][axis]) for axis in range(3))
    rlist2 = float(fixture_meta["rlist_nm"]) ** 2
    reference_bits = geometry_bits = missing_bits = extra_bits = 0
    differing_warps = 0
    for sci_row in sci:
        for group in range(sci_row[2], sci_row[3]):
            row = packed[group]
            for warp in range(2):
                reference = row[4 + 2 * warp]
                geometric = geometry_mask(values, sci_row, row, box, rlist2, warp)
                reference_bits += reference.bit_count()
                geometry_bits += geometric.bit_count()
                missing_bits += (reference & ~geometric).bit_count()
                extra_bits += (geometric & ~reference).bit_count()
                differing_warps += reference != geometric
    return {
        "target": target,
        "rlist_nm": float(fixture_meta["rlist_nm"]),
        "box_nm": box,
        "sci_count": len(sci),
        "packed_groups": len(packed),
        "reference_cluster_bits": reference_bits,
        "geometry_cluster_bits": geometry_bits,
        "missing_reference_bits": missing_bits,
        "extra_geometry_bits": extra_bits,
        "geometry_excess_fraction": extra_bits / reference_bits,
        "differing_warps": differing_warps,
    }


def main() -> None:
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("usage: analyze_nbnxm_geometry_work.py CAPTURE_ROOT")
    root = Path(sys.argv[1])
    report = {
        "schema": "spiral-md.nbnxm-geometry-work/v1",
        "scope": "frozen cluster bounding-box geometry masks; not atom-level cutoff pairs",
        "targets": [analyze(target, root) for target in TARGETS],
    }
    (root / "geometry-work-census.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
