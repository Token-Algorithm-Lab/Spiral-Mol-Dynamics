#!/usr/bin/env python3
"""Summarize entity, chain, and non-polymer records from mmCIF files."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any


def logical_lines(text: str) -> list[str]:
    lines: list[str] = []
    iterator = iter(text.splitlines())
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


def parse_loop(lines: list[str], start: int) -> tuple[list[str], list[dict[str, str]], int]:
    tags: list[str] = []
    rows: list[dict[str, str]] = []
    index = start + 1
    while index < len(lines) and lines[index].startswith("_"):
        tags.append(lines[index])
        index += 1
    tokens: list[str] = []
    while index < len(lines):
        line = lines[index]
        if line == "loop_" or line.startswith("_") or line.startswith("data_"):
            break
        tokens.extend(shlex.split(line, posix=False))
        while len(tokens) >= len(tags) and tags:
            values = tokens[: len(tags)]
            tokens = tokens[len(tags) :]
            rows.append(dict(zip(tags, values)))
        index += 1
    return tags, rows, index


def parse_scalar(lines: list[str]) -> dict[str, str]:
    scalars: dict[str, str] = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("_"):
            parts = shlex.split(line, posix=False)
            if len(parts) >= 2:
                scalars[parts[0]] = " ".join(parts[1:]).strip("'\"")
        index += 1
    return scalars


def load_tables(path: Path) -> tuple[dict[str, str], dict[str, list[dict[str, str]]]]:
    lines = logical_lines(path.read_text(errors="replace"))
    scalars = parse_scalar(lines)
    tables: dict[str, list[dict[str, str]]] = {}
    index = 0
    while index < len(lines):
        if lines[index] == "loop_":
            tags, rows, index = parse_loop(lines, index)
            if tags:
                prefix = tags[0].split(".", 1)[0]
                tables.setdefault(prefix, []).extend(rows)
        else:
            index += 1
    return scalars, tables


def strip_quotes(value: str | None) -> str | None:
    if value is None:
        return None
    return value.strip("'\"")


def summarize(path: Path) -> dict[str, Any]:
    scalars, tables = load_tables(path)
    entities = {
        strip_quotes(row.get("_entity.id")): {
            "type": strip_quotes(row.get("_entity.type")),
            "description": strip_quotes(row.get("_entity.pdbx_description")),
        }
        for row in tables.get("_entity", [])
    }
    entity_poly = {
        strip_quotes(row.get("_entity_poly.entity_id")): {
            "type": strip_quotes(row.get("_entity_poly.type")),
            "strands": strip_quotes(row.get("_entity_poly.pdbx_strand_id")),
        }
        for row in tables.get("_entity_poly", [])
    }
    asym = []
    for row in tables.get("_struct_asym", []):
        entity_id = strip_quotes(row.get("_struct_asym.entity_id"))
        asym.append(
            {
                "asym_id": strip_quotes(row.get("_struct_asym.id")),
                "entity_id": entity_id,
                "entity": entities.get(entity_id),
                "polymer": entity_poly.get(entity_id),
            }
        )
    nonpoly = []
    for row in tables.get("_pdbx_entity_nonpoly", []):
        entity_id = strip_quotes(row.get("_pdbx_entity_nonpoly.entity_id"))
        comp_id = strip_quotes(row.get("_pdbx_entity_nonpoly.comp_id"))
        name = strip_quotes(row.get("_pdbx_entity_nonpoly.name"))
        if comp_id not in {"HOH", "DOD"}:
            nonpoly.append({"entity_id": entity_id, "comp_id": comp_id, "name": name})
    return {
        "file": str(path),
        "entry_id": strip_quotes(scalars.get("_entry.id")),
        "title": strip_quotes(scalars.get("_struct.title")),
        "polymer_entities": entity_poly,
        "asym_units": asym,
        "nonwater_nonpolymer_entities": nonpoly,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cif", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.cif], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
