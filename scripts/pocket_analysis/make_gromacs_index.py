#!/usr/bin/env python3
"""Create a GROMACS index from a generic pocket-analysis JSON config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pocket_config import load_config, molecule_offsets, residue_label


def parse_moleculetype_atoms(topology: Path) -> dict[str, list[dict[str, object]]]:
    molecules: dict[str, list[dict[str, object]]] = {}
    current = None
    in_atoms = False
    lines = topology.read_text(errors="replace").splitlines()
    previous = ""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped != "[ atoms ]":
            in_atoms = False
            if stripped == "[ moleculetype ]":
                current = None
            previous = stripped
            continue
        if current is None and stripped and not stripped.startswith(";") and previous == "; Name            nrexcl":
            current = stripped.split()[0]
            molecules.setdefault(current, [])
            previous = stripped
            continue
        if stripped == "[ atoms ]":
            in_atoms = current is not None
            previous = stripped
            continue
        if in_atoms and stripped and not stripped.startswith(";"):
            fields = stripped.split(";", 1)[0].split()
            if len(fields) >= 8 and fields[0].isdigit():
                molecules[current].append(
                    {
                        "local": int(fields[0]),
                        "resnr": int(fields[2]),
                        "residue": fields[3],
                        "atom": fields[4],
                        "mass": float(fields[7]),
                    }
                )
        previous = stripped
    return molecules


def chunks(values: list[int], width: int = 15) -> list[str]:
    return [" ".join(str(v) for v in values[i : i + width]) for i in range(0, len(values), width)]


def is_heavy(atom: dict[str, object]) -> bool:
    atom_name = str(atom["atom"])
    return float(atom["mass"]) > 1.5 and not atom_name.lstrip("0123456789").upper().startswith("H")


def build_groups(config: dict[str, object], molecules: dict[str, list[dict[str, object]]]) -> tuple[dict[str, list[int]], dict[str, object]]:
    atom_counts = {name: len(atoms) for name, atoms in molecules.items()}
    offsets = molecule_offsets(config, atom_counts)
    groups: dict[str, list[int]] = {"pocket_all": [], "pocket_heavy": []}
    role_groups: dict[str, list[int]] = {}
    diagnostics: dict[str, object] = {"residues": {}, "molecule_offsets": offsets}

    role_by_molecule = {m["name"]: m["role"] for m in config["molecules"]}
    heavy_group_by_molecule = {
        m["name"]: m.get("heavy_group", f"{m['role'].replace(' ', '_')}_pocket_heavy")
        for m in config["molecules"]
    }
    for residue in config["pocket"]["residues"]:
        molecule = residue["molecule"]
        resnr = int(residue["resnr"])
        resname = str(residue["resname"])
        label = residue_label(config, residue)
        atoms = [
            int(atom["local"]) + offsets[molecule]
            for atom in molecules[molecule]
            if int(atom["resnr"]) == resnr and str(atom["residue"]).upper() == resname.upper()
        ]
        heavy = [
            int(atom["local"]) + offsets[molecule]
            for atom in molecules[molecule]
            if int(atom["resnr"]) == resnr and str(atom["residue"]).upper() == resname.upper() and is_heavy(atom)
        ]
        if not atoms or not heavy:
            raise RuntimeError(f"Missing atoms or heavy atoms for {label} in molecule {molecule}")
        groups[label] = sorted(set(heavy))
        groups["pocket_all"].extend(atoms)
        groups["pocket_heavy"].extend(heavy)
        role = role_by_molecule[molecule]
        role_key = heavy_group_by_molecule[molecule]
        role_groups.setdefault(role_key, []).extend(heavy)
        diagnostics["residues"][label] = {
            "molecule": molecule,
            "role": role,
            "resnr": resnr,
            "resname": resname,
            "atoms": len(atoms),
            "heavy": len(heavy),
            "first_atom": heavy[0],
        }

    groups.update(role_groups)
    for key in list(groups):
        groups[key] = sorted(set(groups[key]))
    diagnostics["groups"] = {key: len(value) for key, value in groups.items()}
    return groups, diagnostics


def write_index(groups: dict[str, list[int]], output: Path) -> None:
    with output.open("w", encoding="utf-8") as handle:
        for name, atoms in groups.items():
            handle.write(f"[ {name} ]\n")
            for line in chunks(atoms):
                handle.write(line + "\n")
            handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    molecules = parse_moleculetype_atoms(args.topology)
    groups, diagnostics = build_groups(config, molecules)
    write_index(groups, args.output)
    diag_path = args.output.with_suffix(".json")
    diag_path.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"index": str(args.output), "diagnostics": str(diag_path), "groups": diagnostics["groups"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
