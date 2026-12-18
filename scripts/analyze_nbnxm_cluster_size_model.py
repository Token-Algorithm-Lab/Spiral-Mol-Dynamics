"""Static 8-atom versus 4-atom NBNXM tile model on frozen captures."""

import json
from pathlib import Path
import struct

import numpy as np


SCI = struct.Struct("<4i")
PACKED = struct.Struct("<4iIiIi")
TARGETS = ("1s3v", "3ptb", "1of6", "1hsg", "9nwy")


def records(path: Path, fmt: struct.Struct):
    data = path.read_bytes()
    return list(fmt.iter_unpack(data))


def floats(path: Path):
    data = path.read_bytes()
    return np.frombuffer(data, dtype="<f4").reshape(-1, 4)[:, :3].copy()


def percentile(values, fraction):
    return float(np.percentile(values, fraction * 100.0))


def old_pairs(sci, packed):
    i_values = []
    j_values = []
    shifts = []
    sci_ids = []
    for sci_id, (i_cell, shift, begin, end) in enumerate(sci):
        for group in range(begin, end):
            row = packed[group]
            union = row[4] | row[6]
            for slot, j_cluster in enumerate(row[:4]):
                for i_sub in range(8):
                    if union & (1 << (slot * 8 + i_sub)):
                        i_values.append(i_cell * 8 + i_sub)
                        j_values.append(j_cluster)
                        shifts.append(shift)
                        sci_ids.append(sci_id)
    return (np.asarray(i_values, dtype=np.int32),
            np.asarray(j_values, dtype=np.int32),
            np.asarray(shifts, dtype=np.int8),
            np.asarray(sci_ids, dtype=np.int32))


def model(coords, box, rlist, rcoulomb, old_i, old_j, shift_ids, size):
    ratio = 8 // size
    tile_count = len(old_i) * ratio * ratio
    i_base = np.repeat(old_i, ratio * ratio) * 8
    j_base = np.repeat(old_j, ratio * ratio) * 8
    i_sub = np.tile(np.repeat(np.arange(ratio, dtype=np.int32), ratio), len(old_i))
    j_sub = np.tile(np.tile(np.arange(ratio, dtype=np.int32), ratio), len(old_i))
    i_starts = i_base + i_sub * size
    j_starts = j_base + j_sub * size
    tile_shift = np.repeat(shift_ids, ratio * ratio)
    shifts = np.asarray([
        (index % 5 - 2, index // 5 % 3 - 1, index // 15 - 1)
        for index in range(23)
    ], dtype=np.float32) * np.asarray(box, dtype=np.float32)
    rlist2 = rlist * rlist
    rcut2 = rcoulomb * rcoulomb
    candidate = np.zeros(tile_count, dtype=bool)
    active = np.zeros(tile_count, dtype=np.int16)
    for start in range(0, tile_count, 100000):
        stop = min(start + 100000, tile_count)
        i_idx = i_starts[start:stop, None] + np.arange(size, dtype=np.int32)[None, :]
        j_idx = j_starts[start:stop, None] + np.arange(size, dtype=np.int32)[None, :]
        i_xyz = coords[i_idx]
        j_xyz = coords[j_idx]
        delta = i_xyz[:, None, :, :] + shifts[tile_shift[start:stop], None, None, :] - j_xyz[:, :, None, :]
        d2 = np.sum(delta * delta, axis=3)
        gap_lo = np.maximum(0.0, np.max(j_xyz, axis=1)[:, None, :] - np.min(i_xyz, axis=1)[:, None, :] - shifts[tile_shift[start:stop]])
        gap_hi = np.maximum(0.0, np.min(i_xyz, axis=1)[:, None, :] + shifts[tile_shift[start:stop]] - np.max(j_xyz, axis=1)[:, None, :])
        candidate[start:stop] = np.sum(np.maximum(gap_lo, gap_hi) ** 2, axis=2)[:, 0] < rlist2
        active[start:stop] = (d2 < rcut2).sum(axis=(1, 2))
    candidate_active = active[candidate]
    retained = candidate_active > 0
    return {
        "cluster_size": size,
        "candidate_tiles": int(candidate.sum()),
        "candidate_atom_pairs": int(candidate.sum() * size * size),
        "cutoff_active_atom_pairs": int(candidate_active.sum()),
        "cutoff_inactive_fraction": float(1.0 - candidate_active.sum() / (len(candidate_active) * size * size)) if len(candidate_active) else 0.0,
        "empty_tile_fraction": float(np.count_nonzero(candidate_active == 0) / len(candidate_active)) if len(candidate_active) else 0.0,
        "retained_tile_inactive_fraction": float(1.0 - candidate_active[retained].sum() / (retained.sum() * size * size)) if retained.any() else 0.0,
        "retained_active_pairs_p50": int(np.median(candidate_active[retained])) if retained.any() else 0,
    }


def analyze(target: str, root: Path) -> dict:
    grid = root / target / "grid"
    fixture = root / target / "fixture"
    meta = json.loads((grid / "metadata.json").read_text())
    fmeta = json.loads((fixture / "metadata.json").read_text())
    sci = records(fixture / "sci.bin", SCI)
    packed = records(fixture / "cj_packed.bin", PACKED)
    old_i, old_j, shift_ids, sci_ids = old_pairs(sci, packed)
    coords = floats(grid / "reordered_x.bin")
    box = tuple(float(meta["box_nm"][axis][axis]) for axis in range(3))
    return {
        "target": target,
        "old_cluster_pairs": int(len(old_i)),
        "models": [model(coords, box, float(fmeta["rlist_nm"]), 1.0, old_i, old_j, shift_ids, size)
                    for size in (8, 4)],
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--target", choices=TARGETS)
    args = parser.parse_args()
    targets = (args.target,) if args.target else TARGETS
    report = {"schema": "spiral-md.nbnxm-cluster-size-model/v1",
              "scope": "static geometry/work model; no force kernel or trajectory claim",
              "targets": [analyze(target, args.root) for target in targets]}
    (args.root / "cluster-size-model.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
