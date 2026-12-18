"""Count atom-level cutoff activity inside frozen NBNXM cluster-pair work."""

import json
from pathlib import Path
import struct

import numpy as np


SCI = struct.Struct("<4i")
PACKED = struct.Struct("<4iIiIi")
TARGETS = ("1s3v", "3ptb", "1of6", "1hsg", "9nwy")


def records(path: Path, fmt: struct.Struct):
    data = path.read_bytes()
    if len(data) % fmt.size:
        raise ValueError(f"unaligned {path}")
    return list(fmt.iter_unpack(data))


def floats(path: Path):
    data = path.read_bytes()
    if len(data) % 4:
        raise ValueError(f"unaligned coordinates {path}")
    return struct.unpack("<" + "f" * (len(data) // 4), data)


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def analyze(target: str, root: Path, rcoulomb_nm: float) -> dict:
    grid = root / target / "grid"
    fixture = root / target / "fixture"
    meta = json.loads((grid / "metadata.json").read_text())
    sci = records(fixture / "sci.bin", SCI)
    packed = records(fixture / "cj_packed.bin", PACKED)
    x = np.asarray(floats(grid / "reordered_x.bin"), dtype=np.float32).reshape(-1, 4)[:, :3]
    box = tuple(float(meta["box_nm"][axis][axis]) for axis in range(3))
    rcut2 = rcoulomb_nm * rcoulomb_nm
    tile_count = 0
    for row in packed:
        for warp in range(2):
            tile_count += (row[4 + 2 * warp]).bit_count()
    tile_i = np.empty(tile_count, dtype=np.int32)
    tile_j = np.empty(tile_count, dtype=np.int32)
    tile_warp = np.empty(tile_count, dtype=np.int8)
    tile_shift = np.empty(tile_count, dtype=np.int8)
    tile_sci = np.empty(tile_count, dtype=np.int32)
    cursor = 0
    for sci_index, (i_cell, shift_index, begin, end) in enumerate(sci):
        for group in range(begin, end):
            row = packed[group]
            for slot, j_cluster in enumerate(row[:4]):
                for warp in range(2):
                    active_mask = row[4 + 2 * warp]
                    for i_sub in range(8):
                        if not (active_mask & (1 << (slot * 8 + i_sub))):
                            continue
                        tile_i[cursor] = i_cell * 8 + i_sub
                        tile_j[cursor] = j_cluster
                        tile_warp[cursor] = warp
                        tile_shift[cursor] = shift_index
                        tile_sci[cursor] = sci_index
                        cursor += 1
    if cursor != tile_count:
        raise ValueError(f"tile count mismatch: {cursor} != {tile_count}")
    shifts = np.asarray([
        (index % 5 - 2, index // 5 % 3 - 1, index // 15 - 1)
        for index in range(23)
    ], dtype=np.float32) * np.asarray(box, dtype=np.float32)
    active_counts = np.empty(tile_count, dtype=np.int16)
    for start in range(0, tile_count, 100000):
        stop = min(start + 100000, tile_count)
        i_indices = tile_i[start:stop, None] * 8 + np.arange(8, dtype=np.int32)[None, :]
        j_indices = (tile_j[start:stop, None] * 8
                     + tile_warp[start:stop, None] * 4
                     + np.arange(4, dtype=np.int32)[None, :])
        i_xyz = x[i_indices]
        j_xyz = x[j_indices]
        delta = i_xyz[:, None, :, :] + shifts[tile_shift[start:stop], None, None, :] - j_xyz[:, :, None, :]
        active_counts[start:stop] = (np.sum(delta * delta, axis=3) < rcut2).sum(axis=(1, 2))
    sci_active = np.bincount(tile_sci, weights=active_counts, minlength=len(sci))
    sci_tiles = np.bincount(tile_sci, minlength=len(sci))
    utilization = float(active_counts.sum()) / (tile_count * 32)
    retained = active_counts > 0
    retained_count = int(retained.sum())
    retained_utilization = (float(active_counts[retained].sum())
                            / (retained_count * 32) if retained_count else 0.0)
    return {
        "target": target,
        "rcoulomb_nm": rcoulomb_nm,
        "sci_count": len(sci),
        "candidate_cluster_tiles": int(tile_count),
        "candidate_atom_pairs": int(tile_count * 32),
        "cutoff_active_atom_pairs": int(active_counts.sum()),
        "cutoff_inactive_fraction": 1.0 - utilization,
        "inner_prune_proxy": {
            "outer_tiles": int(tile_count),
            "tiles_with_any_rcoulomb_pair": retained_count,
            "removed_all_inactive_tile_fraction": 1.0 - retained_count / tile_count,
            "retained_tile_inactive_fraction": 1.0 - retained_utilization,
            "retained_tile_active_pairs_p50": int(np.median(active_counts[retained])) if retained_count else 0,
        },
        "warp_tile_utilization": {
            "mean": utilization,
            "p10": percentile(active_counts.tolist(), 0.10) / 32.0,
            "p50": percentile(active_counts.tolist(), 0.50) / 32.0,
            "p90": percentile(active_counts.tolist(), 0.90) / 32.0,
            "zero_fraction": float(np.count_nonzero(active_counts == 0)) / tile_count,
        },
        "active_pairs_per_sci": {
            "p50": float(percentile(sci_active.tolist(), 0.50)),
            "p90": float(percentile(sci_active.tolist(), 0.90)),
            "p99": float(percentile(sci_active.tolist(), 0.99)),
            "max": float(max(sci_active)),
        },
        "tiles_per_sci": {
            "p50": int(percentile(sci_tiles.tolist(), 0.50)),
            "p90": int(percentile(sci_tiles.tolist(), 0.90)),
            "p99": int(percentile(sci_tiles.tolist(), 0.99)),
            "max": int(max(sci_tiles)),
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rcoulomb-nm", type=float, default=1.0)
    args = parser.parse_args()
    report = {
        "schema": "spiral-md.nbnxm-atom-cutoff-work/v1",
        "scope": "frozen reordered coordinates; geometric cutoff activity inside captured cluster pairs",
        "targets": [analyze(target, args.root, args.rcoulomb_nm) for target in TARGETS],
    }
    (args.root / "atom-cutoff-work-census.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
