"""Census frozen NBNXM GPU pair-list work without changing the force kernel."""

import json
from pathlib import Path
import struct
import sys


SCI = struct.Struct("<4i")
PACKED = struct.Struct("<4iIiIi")
EXCLUSION = struct.Struct("<32I")
TARGETS = ("1s3v", "3ptb", "1of6", "1hsg", "9nwy")


def records(path: Path, fmt: struct.Struct):
    data = path.read_bytes()
    if len(data) % fmt.size:
        raise ValueError(f"unaligned {path}")
    return list(fmt.iter_unpack(data))


def analyze(target: str, root: Path) -> dict:
    folder = root / target / "fixture"
    sci = records(folder / "sci.bin", SCI)
    packed = records(folder / "cj_packed.bin", PACKED)
    exclusions = records(folder / "exclusions.bin", EXCLUSION)
    referenced = 0
    candidate_cluster_pairs = 0
    candidate_atom_pairs = 0
    valid_atom_pairs = 0
    groups_per_sci = []
    load_per_sci = []
    negative_j_slots = 0
    for _, _, begin, end in sci:
        if not 0 <= begin <= end <= len(packed):
            raise ValueError(f"bad sci range for {target}: {begin}, {end}")
        referenced += end - begin
        groups_per_sci.append(end - begin)
        sci_load = 0
        for row in packed[begin:end]:
            for slot in row[:4]:
                negative_j_slots += slot < 0
            for warp in range(2):
                active = row[4 + 2 * warp]
                mask = exclusions[row[5 + 2 * warp]]
                for slot in range(4):
                    i_mask = (active >> (slot * 8)) & 0xFF
                    for i_cluster in range(8):
                        if not (i_mask >> i_cluster) & 1:
                            continue
                        candidate_cluster_pairs += 1
                        candidate_atom_pairs += 32
                        # Each exclusion word corresponds to one j-atom/i-atom
                        # pair and stores the active i-cluster bits.
                        active_bit = 1 << (slot * 8 + i_cluster)
                        valid = 0
                        for j in range(4):
                            for i in range(8):
                                valid += bool(mask[j * 8 + i] & active_bit)
                        valid_atom_pairs += valid
                        sci_load += valid
        load_per_sci.append(sci_load)
    ordered = sorted(groups_per_sci)
    loads = sorted(load_per_sci)
    q = lambda values, f: values[min(len(values) - 1, int(f * len(values)))]
    return {
        "target": target,
        "sci_count": len(sci),
        "packed_groups": len(packed),
        "referenced_packed_groups": referenced,
        "candidate_cluster_pairs": candidate_cluster_pairs,
        "candidate_atom_pairs": candidate_atom_pairs,
        "valid_masked_atom_pairs": valid_atom_pairs,
        "masked_fraction": 1.0 - valid_atom_pairs / candidate_atom_pairs,
        "negative_j_slots": negative_j_slots,
        "groups_per_sci": {"p50": q(ordered, 0.50), "p90": q(ordered, 0.90), "p99": q(ordered, 0.99), "max": max(ordered)},
        "valid_pairs_per_sci": {"p50": q(loads, 0.50), "p90": q(loads, 0.90), "p99": q(loads, 0.99), "max": max(loads)},
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: analyze_nbnxm_pairlist_work.py CAPTURE_ROOT")
    root = Path(sys.argv[1])
    rows = [analyze(target, root) for target in TARGETS]
    report = {
        "schema": "spiral-md.nbnxm-pairlist-work/v1",
        "scope": "frozen GPU pairlist masks; candidate-list work, not exact distance-qualified pair count",
        "targets": rows,
    }
    output = root / "pairlist-work-census.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
