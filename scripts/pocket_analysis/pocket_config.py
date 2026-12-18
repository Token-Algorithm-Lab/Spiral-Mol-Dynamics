#!/usr/bin/env python3
"""Shared pocket-analysis configuration helpers.

This module intentionally contains no FcRn-specific defaults.  A system becomes
an analysis target only through an explicit JSON configuration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


AA1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "CYX": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "MSE": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def residue_code(resname: str) -> str:
    return AA1.get(resname.upper(), resname.upper())


def default_residue_label(role: str, resname: str, resnr: str | int) -> str:
    safe_role = role.replace(" ", "_").replace(":", "_")
    return f"{safe_role}_{residue_code(resname)}{resnr}"


def load_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = ["schema_version", "system_id", "molecules", "pocket"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Config is missing required keys: {missing}")
    if not isinstance(config["molecules"], list) or not config["molecules"]:
        raise ValueError("Config 'molecules' must be a non-empty list")
    molecule_names = set()
    for molecule in config["molecules"]:
        for key in ["name", "role"]:
            if key not in molecule:
                raise ValueError(f"Molecule entry missing {key}: {molecule}")
        if molecule["name"] in molecule_names:
            raise ValueError(f"Duplicate molecule name: {molecule['name']}")
        molecule_names.add(molecule["name"])

    pocket = config["pocket"]
    if "residues" not in pocket or not pocket["residues"]:
        raise ValueError("Config pocket.residues must be non-empty")
    residue_labels = set()
    for residue in pocket["residues"]:
        for key in ["molecule", "resnr", "resname"]:
            if key not in residue:
                raise ValueError(f"Pocket residue missing {key}: {residue}")
        if residue["molecule"] not in molecule_names:
            raise ValueError(f"Pocket residue references unknown molecule: {residue['molecule']}")
        label = residue.get("label") or default_residue_label(
            molecule_role(config, residue["molecule"]), residue["resname"], residue["resnr"]
        )
        if label in residue_labels:
            raise ValueError(f"Duplicate pocket residue label: {label}")
        residue_labels.add(label)

    for pair in pocket.get("anchor_pairs", []):
        for key in ["name", "a", "b"]:
            if key not in pair:
                raise ValueError(f"Anchor pair missing {key}: {pair}")
        if pair["a"] not in residue_labels or pair["b"] not in residue_labels:
            raise ValueError(f"Anchor pair references unknown residue label: {pair}")

    hydration = pocket.get("hydration", {})
    if hydration and float(hydration.get("cutoff_nm", 0.0)) <= 0.0:
        raise ValueError("pocket.hydration.cutoff_nm must be positive when set")


def molecule_role(config: dict[str, Any], molecule_name: str) -> str:
    for molecule in config["molecules"]:
        if molecule["name"] == molecule_name:
            return molecule["role"]
    raise KeyError(molecule_name)


def residue_label(config: dict[str, Any], residue: dict[str, Any]) -> str:
    return residue.get("label") or default_residue_label(
        molecule_role(config, residue["molecule"]), residue["resname"], residue["resnr"]
    )


def molecule_offsets(config: dict[str, Any], molecule_atom_counts: dict[str, int]) -> dict[str, int]:
    """Return global atom-number offsets for GROMACS topology molecule order.

    Offsets are 0-based because .top atom numbers are 1-based within each
    moleculetype and GROMACS .ndx atom numbers are 1-based globally.
    """

    offsets: dict[str, int] = {}
    cursor = 0
    for molecule in config["molecules"]:
        name = molecule["name"]
        if name not in molecule_atom_counts:
            raise ValueError(f"Configured molecule {name!r} was not found in topology")
        offsets[name] = cursor
        cursor += molecule_atom_counts[name]
    return offsets
