#!/usr/bin/env python3
"""Convert a serialized OpenMM System plus PDB coordinates to GROMACS files."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from openmm import XmlSerializer, unit
from openmm.app import PDBFile
from parmed.openmm import load_topology


def _box_lengths_angles_nm(topology):
    vectors = topology.getPeriodicBoxVectors()
    if vectors is None:
        return None
    a, b, c = vectors
    return [
        a[0].value_in_unit(unit.nanometer),
        b[1].value_in_unit(unit.nanometer),
        c[2].value_in_unit(unit.nanometer),
        90.0,
        90.0,
        90.0,
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdb", required=True, help="Prepared PDB with coordinates")
    parser.add_argument("--system-xml", required=True, help="Serialized OpenMM System XML")
    parser.add_argument("--out-prefix", required=True, help="Output prefix, without extension")
    parser.add_argument("--receipt", required=True, help="JSON receipt path")
    args = parser.parse_args()

    started = time.perf_counter()
    pdb_path = Path(args.pdb)
    xml_path = Path(args.system_xml)
    out_prefix = Path(args.out_prefix)
    receipt_path = Path(args.receipt)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)

    pdb = PDBFile(str(pdb_path))
    with xml_path.open() as handle:
        system = XmlSerializer.deserialize(handle.read())

    structure = load_topology(pdb.topology, system, xyz=pdb.positions)
    box = _box_lengths_angles_nm(pdb.topology)
    if box is not None:
        structure.box = box

    top_path = out_prefix.with_suffix(".top")
    gro_path = out_prefix.with_suffix(".gro")
    structure.save(str(top_path), overwrite=True)
    structure.save(str(gro_path), overwrite=True)

    receipt = {
        "schema": "spiral.openmm-to-gromacs-conversion.v0.1",
        "pdb": str(pdb_path),
        "system_xml": str(xml_path),
        "top": str(top_path),
        "gro": str(gro_path),
        "atoms": len(structure.atoms),
        "residues": len(structure.residues),
        "box": box,
        "wall_s": time.perf_counter() - started,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
