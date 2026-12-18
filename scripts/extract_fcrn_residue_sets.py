#!/usr/bin/env python3
"""Extract first-pass FcRn pocket and interface residue sets from mmCIF files."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SOLVENT_OR_BUFFER = {
    "HOH",
    "DOD",
    "WAT",
    "GOL",
    "PEG",
    "CIT",
    "SO4",
    "CL",
    "NA",
    "K",
    "MG",
    "CA",
    "ZN",
}


@dataclass(frozen=True)
class Atom:
    model: str
    group: str
    element: str
    atom_id: str
    comp_id: str
    asym_id: str
    entity_id: str
    seq_id: str
    auth_asym_id: str
    auth_seq_id: str
    auth_comp_id: str
    x: float
    y: float
    z: float

    @property
    def residue_key(self) -> tuple[str, str, str, str, str]:
        return (
            self.entity_id,
            self.asym_id,
            self.auth_asym_id,
            self.auth_seq_id or self.seq_id,
            self.auth_comp_id or self.comp_id,
        )


def logical_lines(path: Path) -> list[str]:
    lines: list[str] = []
    iterator = iter(path.read_text(errors="replace").splitlines())
    for line in iterator:
        if line.startswith(";"):
            block = [line[1:]]
            for nested in iterator:
                if nested.startswith(";"):
                    break
                block.append(nested)
            lines.append(" ".join(part.strip() for part in block if part.strip()))
        else:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                lines.append(stripped)
    return lines


def parse_loop(lines: list[str], start: int) -> tuple[str | None, list[dict[str, str]], int]:
    tags: list[str] = []
    index = start + 1
    while index < len(lines) and lines[index].startswith("_"):
        tags.append(lines[index])
        index += 1
    if not tags:
        return None, [], index
    prefix = tags[0].split(".", 1)[0]
    rows: list[dict[str, str]] = []
    tokens: list[str] = []
    while index < len(lines):
        line = lines[index]
        if line == "loop_" or line.startswith("_") or line.startswith("data_"):
            break
        tokens.extend(shlex.split(line, posix=False))
        while len(tokens) >= len(tags):
            row_tokens = tokens[: len(tags)]
            tokens = tokens[len(tags) :]
            rows.append(dict(zip(tags, row_tokens)))
        index += 1
    return prefix, rows, index


def parse_mmcif(path: Path) -> dict[str, list[dict[str, str]]]:
    lines = logical_lines(path)
    tables: dict[str, list[dict[str, str]]] = {}
    index = 0
    while index < len(lines):
        if lines[index] == "loop_":
            prefix, rows, index = parse_loop(lines, index)
            if prefix and rows:
                tables.setdefault(prefix, []).extend(rows)
        else:
            index += 1
    return tables


def clean(value: str | None) -> str:
    if value is None or value in {".", "?"}:
        return ""
    return value.strip("'\"")


def entity_descriptions(tables: dict[str, list[dict[str, str]]]) -> dict[str, str]:
    descriptions: dict[str, str] = {}
    for row in tables.get("_entity", []):
        entity_id = clean(row.get("_entity.id"))
        description = clean(row.get("_entity.pdbx_description"))
        if entity_id:
            descriptions[entity_id] = description
    return descriptions


def atoms_from_tables(tables: dict[str, list[dict[str, str]]]) -> list[Atom]:
    atoms: list[Atom] = []
    for row in tables.get("_atom_site", []):
        try:
            atom = Atom(
                model=clean(row.get("_atom_site.pdbx_PDB_model_num")) or "1",
                group=clean(row.get("_atom_site.group_PDB")),
                element=clean(row.get("_atom_site.type_symbol")).upper(),
                atom_id=clean(row.get("_atom_site.label_atom_id")),
                comp_id=clean(row.get("_atom_site.label_comp_id")),
                asym_id=clean(row.get("_atom_site.label_asym_id")),
                entity_id=clean(row.get("_atom_site.label_entity_id")),
                seq_id=clean(row.get("_atom_site.label_seq_id")),
                auth_asym_id=clean(row.get("_atom_site.auth_asym_id")),
                auth_seq_id=clean(row.get("_atom_site.auth_seq_id")),
                auth_comp_id=clean(row.get("_atom_site.auth_comp_id")),
                x=float(clean(row.get("_atom_site.Cartn_x"))),
                y=float(clean(row.get("_atom_site.Cartn_y"))),
                z=float(clean(row.get("_atom_site.Cartn_z"))),
            )
        except (TypeError, ValueError):
            continue
        if atom.model == "1" and atom.element != "H":
            atoms.append(atom)
    return atoms


def distance2(a: Atom, b: Atom) -> float:
    return (a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2


def residue_record(
    atom: Atom,
    entity_desc: dict[str, str],
    source: str,
    min_distance: float | None = None,
    partner: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "source": source,
        "entity_id": atom.entity_id,
        "entity_description": entity_desc.get(atom.entity_id, ""),
        "label_asym_id": atom.asym_id,
        "auth_asym_id": atom.auth_asym_id,
        "auth_seq_id": atom.auth_seq_id or atom.seq_id,
        "comp_id": atom.auth_comp_id or atom.comp_id,
    }
    if min_distance is not None:
        row["min_distance_A"] = round(min_distance, 3)
    if partner:
        row["partner"] = partner
    return row


def unique_sorted(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    for row in records:
        key = (
            row["source"],
            row["entity_id"],
            row["label_asym_id"],
            row["auth_asym_id"],
            row["auth_seq_id"],
            row["comp_id"],
        )
        prior = best.get(key)
        if prior is None or row.get("min_distance_A", 999) < prior.get("min_distance_A", 999):
            best[key] = row
    return sorted(
        best.values(),
        key=lambda r: (
            r["source"],
            r["entity_id"],
            r["auth_asym_id"],
            int(r["auth_seq_id"]) if str(r["auth_seq_id"]).lstrip("-").isdigit() else 999999,
            r["auth_seq_id"],
            r["comp_id"],
        ),
    )


def ligand_neighborhood(path: Path, ligand_comp_ids: set[str], cutoff: float) -> dict[str, Any]:
    tables = parse_mmcif(path)
    descriptions = entity_descriptions(tables)
    atoms = atoms_from_tables(tables)
    ligands = [atom for atom in atoms if atom.comp_id in ligand_comp_ids or atom.auth_comp_id in ligand_comp_ids]
    receptor = [
        atom
        for atom in atoms
        if atom.group == "ATOM"
        and atom.comp_id not in SOLVENT_OR_BUFFER
        and atom.auth_comp_id not in SOLVENT_OR_BUFFER
    ]
    cutoff2 = cutoff * cutoff
    records: list[dict[str, Any]] = []
    for atom in receptor:
        min_d2 = min((distance2(atom, ligand) for ligand in ligands), default=None)
        if min_d2 is not None and min_d2 <= cutoff2:
            records.append(residue_record(atom, descriptions, path.stem, math.sqrt(min_d2), "ligand"))
    return {
        "source": path.name,
        "ligand_comp_ids": sorted(ligand_comp_ids),
        "cutoff_A": cutoff,
        "ligand_atom_count": len(ligands),
        "residues": unique_sorted(records),
    }


def entity_matches(description: str, terms: tuple[str, ...]) -> bool:
    lowered = description.lower()
    return any(term in lowered for term in terms)


def interface_residues(
    path: Path,
    group_a_terms: tuple[str, ...],
    group_b_terms: tuple[str, ...],
    cutoff: float,
    label: str,
) -> dict[str, Any]:
    tables = parse_mmcif(path)
    descriptions = entity_descriptions(tables)
    atoms = atoms_from_tables(tables)
    group_a_entities = {
        entity_id for entity_id, desc in descriptions.items() if entity_matches(desc, group_a_terms)
    }
    group_b_entities = {
        entity_id for entity_id, desc in descriptions.items() if entity_matches(desc, group_b_terms)
    }
    group_a = [
        atom
        for atom in atoms
        if atom.group == "ATOM"
        and atom.entity_id in group_a_entities
        and atom.comp_id not in SOLVENT_OR_BUFFER
    ]
    group_b = [
        atom
        for atom in atoms
        if atom.group == "ATOM"
        and atom.entity_id in group_b_entities
        and atom.comp_id not in SOLVENT_OR_BUFFER
    ]
    cutoff2 = cutoff * cutoff
    records: list[dict[str, Any]] = []
    for atom in group_a:
        min_d2 = min((distance2(atom, partner) for partner in group_b), default=None)
        if min_d2 is not None and min_d2 <= cutoff2:
            records.append(residue_record(atom, descriptions, path.stem, math.sqrt(min_d2), label))
    return {
        "source": path.name,
        "cutoff_A": cutoff,
        "group_a_entity_descriptions": {
            entity_id: descriptions[entity_id] for entity_id in sorted(group_a_entities)
        },
        "group_b_entity_descriptions": {
            entity_id: descriptions[entity_id] for entity_id in sorted(group_b_entities)
        },
        "group_a_atom_count": len(group_a),
        "group_b_atom_count": len(group_b),
        "residues": unique_sorted(records),
    }


def flatten_residues(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block in blocks:
        rows.extend(block["residues"])
    return unique_sorted(rows)


def canonical_residues(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["entity_description"], row["auth_seq_id"], row["comp_id"])
        prior = best.get(key)
        if prior is None or row.get("min_distance_A", 999) < prior.get("min_distance_A", 999):
            best[key] = {
                "entity_description": row["entity_description"],
                "auth_seq_id": row["auth_seq_id"],
                "comp_id": row["comp_id"],
                "best_source": row["source"],
                "best_min_distance_A": row.get("min_distance_A"),
                "observed_sources": sorted(
                    {
                        item["source"]
                        for item in rows
                        if (
                            item["entity_description"],
                            item["auth_seq_id"],
                            item["comp_id"],
                        )
                        == key
                    }
                ),
            }
    return sorted(
        best.values(),
        key=lambda r: (
            r["entity_description"],
            int(r["auth_seq_id"]) if str(r["auth_seq_id"]).lstrip("-").isdigit() else 999999,
            r["auth_seq_id"],
            r["comp_id"],
        ),
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--structures", type=Path, default=Path("data/fcrn/structures"))
    parser.add_argument("--out", type=Path, default=Path("data/fcrn/residue_sets"))
    parser.add_argument("--cutoff", type=float, default=5.0)
    args = parser.parse_args()

    cavity_blocks = [
        ligand_neighborhood(args.structures / "6C98.cif", {"ER7"}, args.cutoff),
        ligand_neighborhood(args.structures / "6C99.cif", {"EQY"}, args.cutoff),
    ]
    cavity_combined = flatten_residues(cavity_blocks)
    write_json(
        args.out / "ucb_cavity_residues.json",
        {
            "schema": "spiral.fcrn.residue-set.v0.1",
            "name": "ucb_cavity_residues",
            "definition": "FcRn residues with any heavy atom within cutoff of UCB ligand heavy atoms in 6C98/6C99.",
            "cutoff_A": args.cutoff,
            "sources": cavity_blocks,
            "combined_residues": cavity_combined,
            "canonical_residues": canonical_residues(cavity_combined),
        },
    )

    receptor_terms = ("igg receptor fcrn", "beta-2-microglobulin")
    albumin_blocks = [
        interface_residues(
            args.structures / pdb,
            receptor_terms,
            ("serum albumin",),
            args.cutoff,
            "albumin",
        )
        for pdb in ("4K71.cif", "4N0F.cif", "4N0U.cif")
    ]
    albumin_combined = flatten_residues(albumin_blocks)
    write_json(
        args.out / "albumin_interface_residues.json",
        {
            "schema": "spiral.fcrn.residue-set.v0.1",
            "name": "albumin_interface_residues",
            "definition": "FcRn/beta2m residues within cutoff of serum albumin heavy atoms in 4K71/4N0F/4N0U.",
            "cutoff_A": args.cutoff,
            "sources": albumin_blocks,
            "combined_residues": albumin_combined,
            "canonical_residues": canonical_residues(albumin_combined),
        },
    )

    fc_blocks = [
        interface_residues(
            args.structures / "4N0U.cif",
            receptor_terms,
            ("ig gamma-1 chain c region",),
            args.cutoff,
            "fc",
        )
    ]
    fc_combined = flatten_residues(fc_blocks)
    write_json(
        args.out / "fc_interface_residues.json",
        {
            "schema": "spiral.fcrn.residue-set.v0.1",
            "name": "fc_interface_residues",
            "definition": "FcRn/beta2m residues within cutoff of Fc heavy-chain atoms in ternary 4N0U.",
            "cutoff_A": args.cutoff,
            "sources": fc_blocks,
            "combined_residues": fc_combined,
            "canonical_residues": canonical_residues(fc_combined),
        },
    )

    print(
        json.dumps(
            {
                "out": str(args.out),
                "ucb_cavity_count": len(cavity_combined),
                "ucb_cavity_canonical_count": len(canonical_residues(cavity_combined)),
                "albumin_interface_count": len(albumin_combined),
                "albumin_interface_canonical_count": len(canonical_residues(albumin_combined)),
                "fc_interface_count": len(fc_combined),
                "fc_interface_canonical_count": len(canonical_residues(fc_combined)),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
