#!/usr/bin/env python3
"""Derive a static pocket-analysis config from a protein PDB and ligand SDF."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from pocket_config import residue_code


def parse_sdf_atoms(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(errors="replace").splitlines()
    if len(lines) < 4:
        raise ValueError(f"SDF is too short: {path}")
    atom_count = int(lines[3][:3])
    atoms = []
    for line in lines[4 : 4 + atom_count]:
        atoms.append(
            {
                "x": float(line[0:10]),
                "y": float(line[10:20]),
                "z": float(line[20:30]),
                "element": line[31:34].strip() or "C",
            }
        )
    return atoms


def parse_pdb_heavy_atoms(path: Path) -> list[dict[str, Any]]:
    atoms = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        atom_name = line[12:16].strip()
        element = line[76:78].strip().upper() if len(line) >= 78 else ""
        if atom_name.upper().startswith("H") or element == "H":
            continue
        resname = line[17:20].strip()
        if resname in {"HOH", "WAT", "SOL"}:
            continue
        try:
            resnr = int(line[22:26])
            coord = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        atoms.append(
            {
                "atom": atom_name,
                "resname": resname,
                "resnr": resnr,
                "chain": line[21].strip() or "_",
                "coord": coord,
            }
        )
    return atoms


def heavy_ligand_coords(atoms: list[dict[str, Any]]) -> list[tuple[float, float, float]]:
    return [
        (float(atom["x"]), float(atom["y"]), float(atom["z"]))
        for atom in atoms
        if str(atom.get("element", "")).upper() != "H"
    ]


def derive_residues(
    protein_atoms: list[dict[str, Any]], ligand_atoms: list[dict[str, Any]], cutoff_angstrom: float
) -> list[dict[str, Any]]:
    ligand_coords = heavy_ligand_coords(ligand_atoms)
    if not ligand_coords:
        raise ValueError("Ligand has no heavy atoms")
    by_residue: dict[tuple[str, int, str], float] = {}
    for atom in protein_atoms:
        min_distance = min(math.dist(atom["coord"], ligand_atom) for ligand_atom in ligand_coords)
        if min_distance <= cutoff_angstrom:
            key = (atom["chain"], atom["resnr"], atom["resname"])
            by_residue[key] = min(by_residue.get(key, 999.0), min_distance)

    residues = []
    for chain, resnr, resname in sorted(by_residue):
        molecule = f"chain_{chain}"
        residues.append(
            {
                "molecule": molecule,
                "resnr": resnr,
                "resname": resname,
                "label": f"{chain}_{residue_code(resname)}{resnr}",
                "min_distance_angstrom": round(by_residue[(chain, resnr, resname)], 3),
            }
        )
    return residues


def choose_anchor_pairs(residues: list[dict[str, Any]]) -> list[dict[str, str]]:
    if len(residues) < 2:
        return []
    ordered = sorted(residues, key=lambda r: (float(r["min_distance_angstrom"]), str(r["label"])))
    by_chain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for residue in ordered:
        by_chain[str(residue["label"]).split("_", 1)[0]].append(residue)

    pairs = []
    closest = ordered[0]
    farthest = ordered[-1]
    pairs.append(
        {
            "name": f"closest_to_farthest_{closest['label']}_to_{farthest['label']}",
            "a": str(closest["label"]),
            "b": str(farthest["label"]),
        }
    )

    chains = sorted(by_chain)
    if len(chains) >= 2:
        a = by_chain[chains[0]][0]
        b = by_chain[chains[1]][0]
        pairs.append(
            {
                "name": f"cross_chain_{a['label']}_to_{b['label']}",
                "a": str(a["label"]),
                "b": str(b["label"]),
            }
        )

    if len(ordered) >= 4:
        a = ordered[len(ordered) // 3]
        b = ordered[(2 * len(ordered)) // 3]
        if a["label"] != b["label"]:
            pairs.append(
                {
                    "name": f"middle_span_{a['label']}_to_{b['label']}",
                    "a": str(a["label"]),
                    "b": str(b["label"]),
                }
            )
    return pairs[:3]


def build_config(args: argparse.Namespace) -> dict[str, Any]:
    ligand_atoms = parse_sdf_atoms(args.ligand)
    residues = derive_residues(parse_pdb_heavy_atoms(args.protein), ligand_atoms, args.cutoff_angstrom)
    chains = sorted({str(row["label"]).split("_", 1)[0] for row in residues})
    molecules = [
        {
            "name": f"chain_{chain}",
            "role": f"protein_chain_{chain}",
            "heavy_group": f"chain_{chain}_pocket_heavy",
        }
        for chain in chains
    ]
    return {
        "schema_version": "spiral-md.pocket-analysis.v1",
        "system_id": args.system_id,
        "description": (
            f"Static ligand pocket derived from {args.protein} and {args.ligand} "
            f"using protein heavy atoms within {args.cutoff_angstrom:g} A of the ligand."
        ),
        "source": {
            "protein": str(args.protein),
            "ligand": str(args.ligand),
            "ligand_id": args.ligand_id,
            "ligand_atoms": len(ligand_atoms),
            "ligand_heavy_atoms": len(heavy_ligand_coords(ligand_atoms)),
            "selection_cutoff_angstrom": args.cutoff_angstrom,
            "selection_basis": "protein heavy atoms within cutoff of ligand heavy atoms",
        },
        "molecules": molecules,
        "pocket": {
            "residues": residues,
            "anchor_pairs": choose_anchor_pairs(residues),
            "hydration": {
                "cutoff_nm": 0.35,
                "water_resnames": ["SOL", "HOH", "WAT"],
                "oxygen_atom_names": ["OW", "O"],
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protein", required=True, type=Path)
    parser.add_argument("--ligand", required=True, type=Path)
    parser.add_argument("--system-id", required=True)
    parser.add_argument("--ligand-id", required=True)
    parser.add_argument("--cutoff-angstrom", type=float, default=4.5)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = build_config(args)
    if not config["pocket"]["residues"]:
        raise RuntimeError("No pocket residues found; increase cutoff or inspect inputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "system_id": config["system_id"],
                "ligand_atoms": config["source"]["ligand_atoms"],
                "residue_count": len(config["pocket"]["residues"]),
                "anchor_pair_count": len(config["pocket"]["anchor_pairs"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
