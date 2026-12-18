"""Exercise the FcRn GPU final-list C ABI and D2D handoff against frozen data."""

import argparse
import ctypes as ct
import json
from pathlib import Path
import struct
import sys
import time


SCI = struct.Struct("<4i")
PACKED = struct.Struct("<4iIiIi")
EXCLUSION = struct.Struct("<32I")


class Counts(ct.Structure):
    _fields_ = [("sci", ct.c_int), ("packed", ct.c_int),
                ("exclusions", ct.c_int), ("pairs", ct.c_int)]


def main(args):
    grid, fixture = args.grid, args.fixture
    files = ["packed_bounding_boxes.bin", "clusters_per_cell.bin", "reordered_x.bin",
             "grid_atom_indices.bin", "grid_cells.bin", "exclusion_offsets.bin",
             "exclusion_values.bin"]
    host = [ct.create_string_buffer((grid / name).read_bytes()) for name in files]
    n_cells = json.loads((grid / "metadata.json").read_text())["num_cells"]
    n_real = (grid / files[4]).stat().st_size // 4
    n_values = (grid / files[6]).stat().st_size // 4
    if n_cells != 1898 or n_real != 116766 or n_values != 402206:
        raise ValueError("Unexpected FcRn fixture dimensions")
    plugin = ct.CDLL(str(args.library.resolve()))
    plugin.spiralPairlistPrepare.argtypes = ([ct.c_void_p] * 7 + [ct.c_int] * 3
        + [ct.c_float] * 3 + [ct.c_int, ct.c_float, ct.c_void_p, ct.c_void_p, ct.c_int])
    plugin.spiralPairlistPrepare.restype = ct.c_int
    plugin.spiralPairlistCopySci.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int]
    plugin.spiralPairlistCopySci.restype = ct.c_int
    plugin.spiralPairlistCopyDevice.argtypes = [ct.c_void_p] * 5 + [ct.c_int]
    plugin.spiralPairlistCopyDevice.restype = ct.c_int
    cudart = ct.CDLL(args.cudart)
    cudart.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
    cudart.cudaStreamCreate.argtypes = [ct.POINTER(ct.c_void_p)]
    cudart.cudaStreamSynchronize.argtypes = [ct.c_void_p]
    cudart.cudaMemcpy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int]
    cudart.cudaFree.argtypes = [ct.c_void_p]
    cudart.cudaStreamDestroy.argtypes = [ct.c_void_p]
    for name in ("cudaMalloc", "cudaStreamCreate", "cudaStreamSynchronize",
                 "cudaMemcpy", "cudaFree", "cudaStreamDestroy"):
        getattr(cudart, name).restype = ct.c_int

    counts = Counts()
    error = ct.create_string_buffer(512)
    box = ct.c_float(10.620829582214355).value
    rlist = ct.c_float(1.0290000438690186).value
    subcell = ct.c_float(box / 12 / 2).value
    rbb = ct.c_float(rlist - 0.5 * (2 * subcell * subcell) ** 0.5).value
    started = time.perf_counter()
    status = plugin.spiralPairlistPrepare(*host, n_cells, n_real, n_values,
        box, rlist, rbb * rbb, 373, 1314433.9, ct.byref(counts), error, len(error))
    prepare_ms = 1000 * (time.perf_counter() - started)
    if status:
        raise RuntimeError(error.value.decode(errors="replace"))
    sci_host = ct.create_string_buffer(counts.sci * SCI.size)
    if plugin.spiralPairlistCopySci(sci_host, counts.sci, error, len(error)):
        raise RuntimeError(error.value.decode(errors="replace"))

    destinations = [ct.c_void_p() for _ in range(3)]
    sizes = [counts.sci * SCI.size, counts.packed * PACKED.size,
             counts.exclusions * EXCLUSION.size]
    for pointer, size in zip(destinations, sizes):
        if cudart.cudaMalloc(ct.byref(pointer), size):
            raise RuntimeError("cudaMalloc failed")
    stream = ct.c_void_p()
    if cudart.cudaStreamCreate(ct.byref(stream)):
        raise RuntimeError("cudaStreamCreate failed")
    if plugin.spiralPairlistCopyDevice(*destinations, stream, error, len(error)):
        raise RuntimeError(error.value.decode(errors="replace"))
    if cudart.cudaStreamSynchronize(stream):
        raise RuntimeError("D2D handoff stream failed")
    outputs = [ct.create_string_buffer(size) for size in sizes]
    for output, source, size in zip(outputs, destinations, sizes):
        if cudart.cudaMemcpy(output, source, size, 2):
            raise RuntimeError("D2H verification copy failed")
    for pointer in destinations:
        cudart.cudaFree(pointer)
    cudart.cudaStreamDestroy(stream)

    expected_sci = list(SCI.iter_unpack((fixture / "sci.bin").read_bytes()))
    actual_sci = list(SCI.iter_unpack(outputs[0].raw))
    expected_packed = list(PACKED.iter_unpack((fixture / "cj_packed.bin").read_bytes()))
    actual_packed = list(PACKED.iter_unpack(outputs[1].raw))
    expected_excl = list(EXCLUSION.iter_unpack((fixture / "exclusions.bin").read_bytes()))
    actual_excl = list(EXCLUSION.iter_unpack(outputs[2].raw))
    sci_mismatches = sum(a != b for a, b in zip(expected_sci, actual_sci))
    packed_mismatches = 0
    exclusion_mismatches = 0
    for reference, built in zip(expected_packed, actual_packed):
        packed_mismatches += reference[:4] != built[:4]
        for warp in range(2):
            mask = reference[4 + 2 * warp]
            packed_mismatches += mask != built[4 + 2 * warp]
            want_excl = expected_excl[reference[5 + 2 * warp]]
            got_excl = actual_excl[built[5 + 2 * warp]]
            for want, got in zip(want_excl, got_excl):
                exclusion_mismatches += ((want ^ got) & mask).bit_count()
    passed = (counts.sci, counts.packed, counts.exclusions, counts.pairs) == (
        5409, 68411, 19144, 1322550) and sci_mismatches <= 4
    passed &= packed_mismatches == 0 and exclusion_mismatches == 0
    report = {"status": "pass" if passed else "fail", "prepare_ms": prepare_ms,
              "counts": {name: getattr(counts, name) for name, _ in Counts._fields_},
              "sci_mismatches": sci_mismatches,
              "packed_geometry_mismatches": packed_mismatches,
              "active_exclusion_bit_mismatches": exclusion_mismatches}
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--cudart", default="/usr/local/cuda-12.3/lib64/libcudart.so")
    sys.exit(main(parser.parse_args()))
