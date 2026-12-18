"""Reconstruct active FcRn GPU pair-list exclusion bits from frozen topology."""

import argparse
from array import array
import json
from pathlib import Path
import struct
import sys


SCI = struct.Struct("<4i")
PACKED = struct.Struct("<4iIiIi")
EXCLUSION = struct.Struct("<32I")
FULL = 0xFFFFFFFF


def ints(path):
    values = array("i")
    with path.open("rb") as stream:
        values.frombytes(stream.read())
    if sys.byteorder != "little" or values.itemsize != 4:
        raise RuntimeError("Expected little-endian 32-bit integers")
    return values


def records(path, entry):
    data = path.read_bytes()
    if len(data) % entry.size:
        raise ValueError("Invalid record length: " + str(path))
    return list(entry.iter_unpack(data))


def main(args):
    grid, fixture = args.grid, args.fixture
    atom_indices = ints(grid / "grid_atom_indices.bin")
    cell = ints(grid / "grid_cells.bin")
    offsets = ints(grid / "exclusion_offsets.bin")
    values = ints(grid / "exclusion_values.bin")
    sci = records(fixture / "sci.bin", SCI)
    packed = records(fixture / "cj_packed.bin", PACKED)
    exclusions = records(fixture / "exclusions.bin", EXCLUSION)
    if len(offsets) != len(cell) + 1 or offsets[-1] != len(values):
        raise ValueError("Invalid frozen exclusion CSR")
    cleared = {}
    self_bits = 0
    topology_bits = 0

    def clear(group, warp, pair, bit):
        key = (group * 2 + warp) * 32 + pair
        cleared[key] = cleared.get(key, 0) | bit

    for i_cell, shift, begin, end in sci:
        if not 0 <= shift < 23:
            raise ValueError("Unexpected shift index")
        candidates = {}
        for group in range(begin, end):
            row = packed[group]
            for slot in range(4):
                if ((row[4] >> (slot * 8)) & 255) == 0:
                    continue
                j_cluster = row[slot]
                if j_cluster in candidates:
                    raise ValueError("Duplicate J cluster within SCI")
                candidates[j_cluster] = (group, slot)
                if shift == 22 and j_cluster // 8 == i_cell:
                    bit = 1 << (slot * 8 + j_cluster % 8)
                    for warp in range(2):
                        for j in range(4):
                            for i in range(warp * 4 + j, 8):
                                clear(group, warp, j * 8 + i, bit)
                                self_bits += 1
        for i_local in range(64):
            i_index = i_cell * 64 + i_local
            i_atom = atom_indices[i_index]
            if i_atom < 0:
                continue
            i_cluster = i_local // 8
            inner_i = i_local % 8
            for edge in range(offsets[i_atom], offsets[i_atom + 1]):
                j_atom = values[edge]
                if j_atom == i_atom:
                    continue
                j_index = cell[j_atom]
                if shift == 22 and j_index <= i_index:
                    continue
                hit = candidates.get(j_index // 8)
                if hit is None:
                    continue
                group, slot = hit
                bit = 1 << (slot * 8 + i_cluster)
                if packed[group][4] & bit:
                    clear(group, (j_index % 8) // 4, (j_index % 4) * 8 + inner_i, bit)
                    topology_bits += 1

    mismatches = 0
    first = []
    for group, row in enumerate(packed):
        for warp in range(2):
            active = row[4 + 2 * warp]
            exclusion_index = row[5 + 2 * warp]
            for pair in range(32):
                key = (group * 2 + warp) * 32 + pair
                reconstructed = FULL & ~cleared.get(key, 0)
                difference = (reconstructed ^ exclusions[exclusion_index][pair]) & active
                if difference:
                    mismatches += difference.bit_count()
                    if len(first) < 8:
                        first.append({"group": group, "warp": warp, "pair": pair,
                                      "difference": difference})
    result = {"status": "pass" if mismatches == 0 else "fail",
              "sci_count": len(sci), "packed_count": len(packed),
              "self_bit_operations": self_bits, "topology_bit_operations": topology_bits,
              "active_exclusion_bit_mismatches": mismatches, "first_mismatches": first}
    print(json.dumps(result, indent=2))
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    sys.exit(main(parser.parse_args()))
