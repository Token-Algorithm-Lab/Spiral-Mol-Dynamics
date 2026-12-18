#!/usr/bin/env python3
"""Assemble a static protein-ligand complex PDB and geometry receipt."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def parse_sdf(path: Path) -> tuple[list[dict[str, Any]], list[tuple[int, int, int]]]:
    lines = path.read_text(errors="replace").splitlines()
    if len(lines) < 4:
        raise ValueError(f"SDF is too short: {path}")
    atom_count = int(lines[3][:3])
    bond_count = int(lines[3][3:6])
    atoms = []
    for index, line in enumerate(lines[4 : 4 + atom_count], start=1):
        atoms.append(
            {
                "index": index,
                "x": float(line[0:10]),
                "y": float(line[10:20]),
                "z": float(line[20:30]),
                "element": line[31:34].strip() or "C",
            }
        )
    bonds = []
    for line in lines[4 + atom_count : 4 + atom_count + bond_count]:
        bonds.append((int(line[0:3]), int(line[3:6]), int(line[6:9])))
    return atoms, bonds


def parse_protein_atoms(path: Path) -> list[dict[str, Any]]:
    atoms = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        resname = line[17:20].strip()
        if resname in {"HOH", "WAT", "SOL"}:
            continue
        try:
            atoms.append(
                {
                    "line": line,
                    "atom": line[12:16].strip(),
                    "resname": resname,
                    "chain": line[21].strip() or "_",
                    "resnr": int(line[22:26]),
                    "x": float(line[30:38]),
                    "y": float(line[38:46]),
                    "z": float(line[46:54]),
                    "element": (line[76:78].strip() if len(line) >= 78 else line[12:16].strip()[0]).upper(),
                }
            )
        except ValueError:
            continue
    return atoms


def is_heavy(atom: dict[str, Any]) -> bool:
    return str(atom.get("element", "")).upper() != "H" and not str(atom.get("atom", "")).upper().startswith("H")


def coord(atom: dict[str, Any]) -> tuple[float, float, float]:
    return (float(atom["x"]), float(atom["y"]), float(atom["z"]))


def write_complex_pdb(
    protein_atoms: list[dict[str, Any]],
    ligand_atoms: list[dict[str, Any]],
    bonds: list[tuple[int, int, int]],
    output: Path,
    ligand_resname: str = "UNK",
    ligand_chain: str = "L",
    ligand_resnr: int = 1,
) -> None:
    lines = []
    serial = 1
    for atom in protein_atoms:
        base = atom["line"]
        lines.append(f"{base[:6]}{serial:5d}{base[11:]}")
        serial += 1
    ligand_serials = {}
    for atom in ligand_atoms:
        ligand_serials[int(atom["index"])] = serial
        element = str(atom["element"]).upper()
        atom_name = f"{element}{atom['index']}"[:4]
        lines.append(
            f"HETATM{serial:5d} {atom_name:<4s} {ligand_resname:>3s} {ligand_chain:1s}"
            f"{ligand_resnr:4d}    {atom['x']:8.3f}{atom['y']:8.3f}{atom['z']:8.3f}"
            f"  1.00  0.00          {element:>2s}"
        )
        serial += 1
    for a, b, _order in bonds:
        lines.append(f"CONECT{ligand_serials[a]:5d}{ligand_serials[b]:5d}")
    lines.append("END")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_receipt(
    protein: Path,
    ligand: Path,
    protein_atoms: list[dict[str, Any]],
    ligand_atoms: list[dict[str, Any]],
    bonds: list[tuple[int, int, int]],
    output_complex: Path,
    cutoff_angstrom: float,
) -> dict[str, Any]:
    protein_heavy = [atom for atom in protein_atoms if is_heavy(atom)]
    ligand_heavy = [atom for atom in ligand_atoms if is_heavy(atom)]
    residue_distances: dict[tuple[str, int, str], float] = {}
    close_contacts = 0
    min_distance = None
    for patom in protein_heavy:
        distances = [math.dist(coord(patom), coord(latom)) for latom in ligand_heavy]
        if not distances:
            continue
        atom_min = min(distances)
        min_distance = atom_min if min_distance is None else min(min_distance, atom_min)
        if atom_min < 1.2:
            close_contacts += 1
        if atom_min <= cutoff_angstrom:
            key = (patom["chain"], int(patom["resnr"]), patom["resname"])
            residue_distances[key] = min(residue_distances.get(key, 999.0), atom_min)

    residues = [
        {
            "chain": chain,
            "resnr": resnr,
            "resname": resname,
            "min_distance_angstrom": round(distance, 3),
        }
        for (chain, resnr, resname), distance in sorted(residue_distances.items())
    ]
    return {
        "schema_version": "spiral-md.static-complex-receipt.v1",
        "protein": str(protein),
        "ligand": str(ligand),
        "complex_pdb": str(output_complex),
        "ligand_chain": "L",
        "ligand_resname": "UNK",
        "ligand_resnr": 1,
        "protein_atom_count": len(protein_atoms),
        "protein_heavy_atom_count": len(protein_heavy),
        "ligand_atom_count": len(ligand_atoms),
        "ligand_heavy_atom_count": len(ligand_heavy),
        "ligand_bond_count": len(bonds),
        "minimum_protein_ligand_heavy_distance_angstrom": round(min_distance, 3) if min_distance is not None else None,
        "protein_heavy_atoms_within_1p2_angstrom": close_contacts,
        "pocket_cutoff_angstrom": cutoff_angstrom,
        "pocket_residue_count": len(residues),
        "pocket_residues": residues,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protein", required=True, type=Path)
    parser.add_argument("--ligand", required=True, type=Path)
    parser.add_argument("--complex-output", required=True, type=Path)
    parser.add_argument("--receipt-output", required=True, type=Path)
    parser.add_argument("--cutoff-angstrom", type=float, default=4.5)
    args = parser.parse_args()

    protein_atoms = parse_protein_atoms(args.protein)
    ligand_atoms, bonds = parse_sdf(args.ligand)
    write_complex_pdb(protein_atoms, ligand_atoms, bonds, args.complex_output)
    receipt = build_receipt(
        args.protein, args.ligand, protein_atoms, ligand_atoms, bonds, args.complex_output, args.cutoff_angstrom
    )
    args.receipt_output.parent.mkdir(parents=True, exist_ok=True)
    args.receipt_output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
