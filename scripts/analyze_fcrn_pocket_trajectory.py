#!/usr/bin/env python3
"""Analyze FcRn pocket features from a continuous MD trajectory.

The script uses the frozen UCB-cavity residue set as a first-pass pocket
definition and reports geometry, opening distances, residue RMSF, and pocket
hydration. It intentionally avoids binding-affinity claims.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


ROLE_BY_ENTITY = {
    "IgG receptor FcRn large subunit p51": "FcRn",
    "Beta-2-microglobulin": "B2M",
}

DEFAULT_OPENING_PAIRS = (
    ("FcRn:W29", "FcRn:F234"),
    ("FcRn:W29", "FcRn:P228"),
    ("FcRn:F234", "B2M:L64"),
    ("FcRn:D231", "B2M:H51"),
    ("FcRn:Q33", "B2M:Y63"),
)

WATER_NAMES = {"HOH", "SOL", "WAT", "TIP3", "TIP3P"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def residue_code(name: str) -> str:
    table = {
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
        "PHE": "F",
        "PRO": "P",
        "SER": "S",
        "THR": "T",
        "TRP": "W",
        "TYR": "Y",
        "VAL": "V",
    }
    return table.get(name.upper(), name.upper())


def canonical_name(name: str) -> str:
    return {"HIE": "HIS", "HID": "HIS", "HIP": "HIS", "CYX": "CYS"}.get(name.upper(), name.upper())


def chain_id(chain: Any) -> str:
    value = getattr(chain, "chain_id", None)
    if value is None:
        value = getattr(chain, "id", "")
    return str(value or "")


def atom_is_heavy(atom: Any) -> bool:
    element = getattr(atom, "element", None)
    symbol = getattr(element, "symbol", "") if element is not None else ""
    return symbol.upper() != "H" and not atom.name.lstrip("0123456789").startswith("H")


def residue_label(role: str, residue_name: str, seq: str | int) -> str:
    return f"{role}:{residue_code(residue_name)}{seq}"


def load_canonical_residues(selection: Path) -> list[dict[str, str]]:
    data = json.loads(selection.read_text(encoding="utf-8"))
    records = []
    for row in data["canonical_residues"]:
        role = ROLE_BY_ENTITY.get(row["entity_description"])
        if role is None:
            continue
        records.append(
            {
                "role": role,
                "seq": str(row["auth_seq_id"]),
                "name": canonical_name(row["comp_id"]),
                "label": residue_label(role, row["comp_id"], row["auth_seq_id"]),
            }
        )
    return records


def chain_matches(chain: Any, wanted_id: str | None, wanted_index: int | None) -> bool:
    if wanted_id is not None and chain_id(chain) == wanted_id:
        return True
    if wanted_index is not None and int(chain.index) == wanted_index:
        return True
    return False


def select_pocket_residues(
    topology: Any,
    canonical: list[dict[str, str]],
    large_chain: str | None,
    b2m_chain: str | None,
    large_chain_index: int | None,
    b2m_chain_index: int | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    chain_config = {
        "FcRn": (large_chain, large_chain_index),
        "B2M": (b2m_chain, b2m_chain_index),
    }
    selected: dict[str, Any] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    for row in canonical:
        wanted_chain, wanted_index = chain_config[row["role"]]
        matches = []
        for residue in topology.residues:
            if not chain_matches(residue.chain, wanted_chain, wanted_index):
                continue
            if str(residue.resSeq) != row["seq"]:
                continue
            if canonical_name(residue.name) != row["name"]:
                continue
            matches.append(residue)
        diagnostics[row["label"]] = {
            "expected_role": row["role"],
            "expected_seq": row["seq"],
            "expected_name": row["name"],
            "matches": len(matches),
        }
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one topology residue for {row['label']}, found {len(matches)}")
        selected[row["label"]] = matches[0]
    return selected, diagnostics


def residue_heavy_atoms(residue: Any) -> list[int]:
    return [atom.index for atom in residue.atoms if atom_is_heavy(atom)]


def residue_ca_atoms(residues: dict[str, Any]) -> list[int]:
    atoms = []
    for residue in residues.values():
        atoms.extend(atom.index for atom in residue.atoms if atom.name == "CA")
    return atoms


def centroid_distance_A(xyz_nm: Any, atoms_a: list[int], atoms_b: list[int]) -> float:
    center_a = [
        sum(float(xyz_nm[index][axis]) for index in atoms_a) / len(atoms_a)
        for axis in range(3)
    ]
    center_b = [
        sum(float(xyz_nm[index][axis]) for index in atoms_b) / len(atoms_b)
        for axis in range(3)
    ]
    return math.sqrt(sum((center_a[axis] - center_b[axis]) ** 2 for axis in range(3))) * 10.0


def radius_of_gyration_A(xyz_nm: Any, atom_indices: Any) -> float:
    import numpy as np

    coords = xyz_nm[atom_indices]
    center = coords.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((coords - center) ** 2, axis=1))) * 10.0)


def finite_summary(values: list[float]) -> dict[str, float | int | None]:
    clean = sorted(float(v) for v in values if math.isfinite(v))
    if not clean:
        return {"count": 0, "median": None, "p05": None, "p95": None, "min": None, "max": None}

    def percentile(percent: float) -> float:
        if len(clean) == 1:
            return clean[0]
        position = (len(clean) - 1) * percent / 100.0
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return clean[lower]
        fraction = position - lower
        return clean[lower] * (1.0 - fraction) + clean[upper] * fraction

    return {
        "count": len(clean),
        "median": percentile(50),
        "p05": percentile(5),
        "p95": percentile(95),
        "min": clean[0],
        "max": clean[-1],
    }


def water_oxygen_indices(topology: Any) -> Any:
    import numpy as np

    atoms = []
    for atom in topology.atoms:
        residue = atom.residue
        element = getattr(atom, "element", None)
        symbol = getattr(element, "symbol", "") if element is not None else ""
        if residue.name.upper() in WATER_NAMES and (symbol.upper() == "O" or atom.name.upper().startswith("O")):
            atoms.append(atom.index)
    return np.array(atoms, dtype=int)


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    import mdtraj as md
    import numpy as np

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    reference = md.load_frame(str(args.trajectory), 0, top=str(args.topology))
    topology = reference.topology
    canonical = load_canonical_residues(args.selection)
    pocket_residues, selection_diagnostics = select_pocket_residues(
        topology,
        canonical,
        args.large_chain,
        args.b2m_chain,
        args.large_chain_index,
        args.b2m_chain_index,
    )
    residue_atoms = {label: residue_heavy_atoms(residue) for label, residue in pocket_residues.items()}
    if any(not atoms for atoms in residue_atoms.values()):
        empty = [label for label, atoms in residue_atoms.items() if not atoms]
        raise ValueError(f"Pocket residues without heavy atoms: {empty}")
    pocket_heavy = np.array(sorted({atom for atoms in residue_atoms.values() for atom in atoms}), dtype=int)
    align_atoms = residue_ca_atoms(pocket_residues)
    if len(align_atoms) < 3:
        align_atoms = list(pocket_heavy)
    water_oxygen = water_oxygen_indices(topology)
    opening_pairs = [
        pair for pair in DEFAULT_OPENING_PAIRS if pair[0] in residue_atoms and pair[1] in residue_atoms
    ]

    reference.superpose(reference, atom_indices=align_atoms)
    reference_xyz = reference.xyz[0].copy()
    residue_square_displacement: dict[str, list[float]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    frames_seen = 0

    for chunk in md.iterload(str(args.trajectory), top=str(args.topology), chunk=args.chunk_size, stride=args.stride):
        chunk.superpose(reference, atom_indices=align_atoms)
        for local in range(chunk.n_frames):
            xyz = chunk.xyz[local]
            row: dict[str, Any] = {
                "frame": frames_seen * args.stride,
                "time_ps": float(chunk.time[local]) if chunk.time is not None and len(chunk.time) else None,
                "pocket_rg_A": radius_of_gyration_A(xyz, pocket_heavy),
            }
            for left, right in opening_pairs:
                key = f"distance_{left}_to_{right}_A".replace(":", "_")
                row[key] = centroid_distance_A(xyz, residue_atoms[left], residue_atoms[right])
            for label, atoms in residue_atoms.items():
                delta = xyz[atoms] - reference_xyz[atoms]
                residue_square_displacement[label].append(float(np.mean(np.sum(delta * delta, axis=1))))
            records.append(row)
            frames_seen += 1

        if water_oxygen.size:
            neighbors = md.compute_neighbors(
                chunk,
                args.hydration_cutoff_A / 10.0,
                query_indices=pocket_heavy,
                haystack_indices=water_oxygen,
            )
            start = len(records) - chunk.n_frames
            for local, frame_neighbors in enumerate(neighbors):
                water_residues = {topology.atom(int(index)).residue.index for index in frame_neighbors}
                records[start + local]["pocket_water_count"] = len(water_residues)
        else:
            for row in records[-chunk.n_frames :]:
                row["pocket_water_count"] = 0

    if not records:
        raise ValueError("No trajectory frames were analyzed")

    timeseries = output / "pocket_timeseries.csv"
    fields = list(records[0].keys())
    with timeseries.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    rmsf_rows = []
    for label, values in residue_square_displacement.items():
        residue = pocket_residues[label]
        rmsf_rows.append(
            {
                "residue": label,
                "chain_id": chain_id(residue.chain),
                "chain_index": residue.chain.index,
                "resSeq": residue.resSeq,
                "name": residue.name,
                "heavy_atom_rmsf_A": float(np.sqrt(np.mean(values)) * 10.0),
            }
        )
    rmsf_rows.sort(key=lambda row: (row["residue"].split(":")[0], int(row["resSeq"])))
    rmsf_path = output / "pocket_residue_rmsf.csv"
    with rmsf_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rmsf_rows[0].keys()))
        writer.writeheader()
        writer.writerows(rmsf_rows)

    metric_names = [name for name in fields if name not in {"frame", "time_ps"}]
    summary = {
        "schema_version": "spiral-md.fcrn-pocket-analysis.v1",
        "scope": "FcRn pocket feature extraction from an existing continuous trajectory; no affinity or efficacy claim",
        "inputs": {
            "topology": str(args.topology.resolve()),
            "trajectory": str(args.trajectory.resolve()),
            "selection": str(args.selection.resolve()),
            "topology_sha256": sha256(args.topology),
            "trajectory_sha256": sha256(args.trajectory),
            "selection_sha256": sha256(args.selection),
        },
        "analysis": {
            "frames_analyzed": len(records),
            "stride": args.stride,
            "hydration_cutoff_A": args.hydration_cutoff_A,
            "large_chain": args.large_chain,
            "b2m_chain": args.b2m_chain,
            "large_chain_index": args.large_chain_index,
            "b2m_chain_index": args.b2m_chain_index,
            "pocket_residue_count": len(pocket_residues),
            "pocket_heavy_atom_count": int(len(pocket_heavy)),
            "water_oxygen_count": int(len(water_oxygen)),
            "opening_pairs": opening_pairs,
        },
        "selection_diagnostics": selection_diagnostics,
        "metric_summaries": {name: finite_summary([float(row[name]) for row in records]) for name in metric_names},
        "top_residue_rmsf_A": sorted(rmsf_rows, key=lambda row: -row["heavy_atom_rmsf_A"])[:10],
        "artifacts": {
            "timeseries_csv": timeseries.name,
            "residue_rmsf_csv": rmsf_path.name,
        },
        "limitations": [
            "The pocket is the preexisting 5 Angstrom UCB-cavity geometry selection.",
            "Pocket volume is not estimated here; use MDpocket/POVME on representative frames or the emitted trajectory.",
            "Hydration counts depend on whole-molecule imaging in the input trajectory.",
            "Interpretation requires equilibrated, replicated trajectories and a stock-engine control subset.",
        ],
    }
    (output / "pocket_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("schema_version", "scope", "analysis", "metric_summaries", "artifacts")}, indent=2))
    return summary


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--topology", type=Path, required=True, help="Topology readable by MDTraj, usually PDB/GRO.")
    p.add_argument("--trajectory", type=Path, required=True, help="Continuous trajectory, e.g. XTC/TRR/DCD.")
    p.add_argument(
        "--selection",
        type=Path,
        default=Path("data/fcrn/residue_sets/ucb_cavity_residues.json"),
        help="Canonical FcRn pocket residue selection JSON.",
    )
    p.add_argument("--output", type=Path, required=True, help="New or existing output directory.")
    p.add_argument("--large-chain", default="A", help="Topology chain id for FcRn large subunit.")
    p.add_argument("--b2m-chain", default="B", help="Topology chain id for beta-2-microglobulin.")
    p.add_argument("--large-chain-index", type=int, default=None, help="Fallback chain index for FcRn large subunit.")
    p.add_argument("--b2m-chain-index", type=int, default=None, help="Fallback chain index for beta-2-microglobulin.")
    p.add_argument("--stride", type=int, default=1, help="Analyze every Nth frame.")
    p.add_argument("--chunk-size", type=int, default=50, help="Frames per streaming chunk.")
    p.add_argument("--hydration-cutoff-A", type=float, default=3.5, help="Water oxygen cutoff around pocket heavy atoms.")
    return p


if __name__ == "__main__":
    analyze(parser().parse_args())
