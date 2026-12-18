#!/usr/bin/env python3
"""Freeze a deterministic RCSB holdout queue before preparing or timing targets."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


SEED = "spiral-md-v1008-holdout-20261015-v2"
EXCLUDED = {"1S3V", "3PTB", "1OF6", "1HSG", "9NWY", "1UOU", "1IA1", "3N95", "9ZL4", "6C97", "9QHP"}
ATTRIBUTES = [
    ("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
    ("rcsb_entry_info.resolution_combined", "less_or_equal", 2.0),
    ("rcsb_entry_info.polymer_entity_count_protein", "equals", 1),
    ("rcsb_entry_info.selected_polymer_entity_types", "exact_match", "Protein (only)"),
    ("rcsb_entry_info.deposited_polymer_monomer_count", "greater_or_equal", 150),
    ("rcsb_entry_info.deposited_polymer_monomer_count", "less_or_equal", 450),
    ("rcsb_entry_info.nonpolymer_entity_count", "equals", 0),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    query = {
        "query": {
            "type": "group", "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {
                    "attribute": attribute, "operator": operator, "value": value}}
                for attribute, operator, value in ATTRIBUTES
            ],
        },
        "request_options": {"paginate": {"start": 0, "rows": 10000},
                            "results_verbosity": "minimal"},
        "return_type": "entry",
    }
    body = json.dumps(query, separators=(",", ":")).encode()
    request = Request("https://search.rcsb.org/rcsbsearch/v2/query", data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=45) as response:
        result = json.load(response)
    ids = sorted({row["identifier"].upper() for row in result["result_set"]})
    if len(ids) != result["total_count"]:
        raise RuntimeError(f"incomplete RCSB result: {len(ids)} of {result['total_count']}")
    pool = [pdb_id for pdb_id in ids if len(pdb_id) == 4 and pdb_id not in EXCLUDED]
    ranked = sorted(pool, key=lambda pdb_id: hashlib.sha256(
        f"{SEED}:{pdb_id}".encode()).hexdigest())
    manifest = {
        "schema": "spiral.md.holdout-selection/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Prospective protein-only soluble holdout; preparation failures retained in queue order",
        "seed": SEED,
        "source_url": "https://search.rcsb.org/rcsbsearch/v2/query",
        "query": query,
        "total_count": len(ids),
        "all_ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
        "four_character_pool_count": len(pool),
        "excluded_prior_targets": sorted(EXCLUDED),
        "queue": ranked[:30],
        "selection_rule": "Attempt queue in order; first five prepared systems are analyzed; log all exclusions before performance results",
        "claim_boundary": "Protein-only Amber14SB/TIP3P orthorhombic PME; no ligand, membrane, FEP, or broad equal-error claim until accuracy audit",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: manifest[key] for key in
                      ("total_count", "four_character_pool_count", "all_ids_sha256", "queue")}, indent=2))


if __name__ == "__main__":
    main()
