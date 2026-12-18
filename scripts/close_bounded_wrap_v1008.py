#!/usr/bin/env python3
"""Close the V100-8 bounded-wrap campaign without rewriting raw evidence."""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import subprocess
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def run_text(*args: str) -> str:
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    campaign_path = root / "campaign.json"
    campaign = json.loads(campaign_path.read_text())

    build = campaign["build"]
    candidate_plugin = root / "plugin" / "libspiralesp-bounded-wrap.so"
    candidate_core = root / "build" / "lib" / "libgromacs.so.11.0.0"
    candidate_plugin_sha = sha256(candidate_plugin)
    candidate_core_sha = sha256(candidate_core)
    expected_plugin_sha = build["candidate_plugin_sha256"]
    expected_core_sha = build["candidate_core_sha256"]
    if candidate_plugin_sha != expected_plugin_sha:
        raise RuntimeError("candidate plugin hash changed")
    if candidate_core_sha != expected_core_sha:
        raise RuntimeError("candidate core hash changed")

    spec_paths = sorted(Path(p) for p in glob.glob(str(root / "campaign" / "physical" / "*" / "*.spec.json")))
    spec_checks = []
    for path in spec_paths:
        spec = json.loads(path.read_text())
        inputs = spec.get("inputs", [])
        candidate_inputs = [i for i in inputs if i.get("sha256") == candidate_plugin_sha]
        release_inputs = [i for i in inputs if i.get("sha256") == build["release_plugin_sha256"]]
        spec_checks.append(
            {
                "path": str(path),
                "candidate_plugin_input_count": len(candidate_inputs),
                "release_plugin_input_count": len(release_inputs),
            }
        )
    specs_verified = bool(spec_checks) and all(
        item["candidate_plugin_input_count"] == 1 and item["release_plugin_input_count"] == 0
        for item in spec_checks
    )
    if not specs_verified:
        raise RuntimeError("static run specs do not uniquely identify the candidate plugin")

    readelf = run_text("readelf", "-d", str(candidate_core))
    ldd = run_text("ldd", str(candidate_core))
    needed_lines = [line.strip() for line in readelf.splitlines() if "NEEDED" in line]
    ldd_spiral_lines = [line.strip() for line in ldd.splitlines() if "spiralesp" in line]
    runtime_identity_verified = (
        any("libspiralesp-bounded-wrap.so" in line for line in needed_lines)
        and len(ldd_spiral_lines) == 1
        and str(candidate_plugin) in ldd_spiral_lines[0]
    )
    if not runtime_identity_verified:
        raise RuntimeError("candidate runtime dependency identity is not unique")

    static_rows = campaign["static"]
    report_plugin_hashes = sorted(
        {
            json.loads(Path(row["report_path"]).read_text()).get("artifacts_sha256", {}).get("plugin")
            for row in static_rows
        }
    )
    report_plugin_hashes = [value for value in report_plugin_hashes if value]
    identity = {
        "schema": "spiral.md.static-identity-correction/v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "bounded-wrap campaign static runs only",
        "raw_reports_modified": False,
        "reason": (
            "The static scorer copied the release plugin hash from a fixed metadata constant. "
            "The immutable run specs and the candidate core runtime dependency identify the "
            "bounded-wrap plugin actually loaded for all charged and zero-charge runs."
        ),
        "raw_report_plugin_hashes": report_plugin_hashes,
        "canonical_plugin": {
            "path": str(candidate_plugin),
            "sha256": candidate_plugin_sha,
        },
        "canonical_core": {
            "path": str(candidate_core),
            "sha256": candidate_core_sha,
        },
        "spec_count": len(spec_paths),
        "all_specs_uniquely_include_candidate_plugin": specs_verified,
        "runtime_identity_verified": runtime_identity_verified,
        "readelf_needed": needed_lines,
        "ldd_spiral_lines": ldd_spiral_lines,
        "spec_checks": spec_checks,
    }
    identity_path = root / "canonical-static-identity-correction.json"
    write_json(identity_path, identity)

    baseline = float(campaign["rates"]["baseline_ns_day"])
    candidate = float(campaign["rates"]["candidate_ns_day"])
    endpoint_ratio = candidate / baseline
    endpoint_change_pct = (endpoint_ratio - 1.0) * 100.0
    nominal_passes = sum(all(row["nominal"].values()) for row in static_rows)
    effective_passes = sum(all(row["effective"].values()) for row in static_rows)
    stage = {row["arm"]: row for row in campaign["stage"]}
    baseline_stage = stage["baseline-stage"]["native_final"]["stage_timing"]
    candidate_stage = stage["candidate-stage"]["native_final"]["stage_timing"]

    decision = {
        "schema": "spiral.md.candidate-decision/v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "candidate": "exact guarded one-period wrap with modulo fallback",
        "host": campaign["host"],
        "raw_campaign_sha256": sha256(campaign_path),
        "raw_campaign_status": campaign["status"],
        "raw_campaign_performance_claim_authorized": campaign["performance_claim_authorized"],
        "raw_flag_interpretation": (
            "The raw flag denotes completed campaign automation. It is superseded here for "
            "promotion because the paired endpoint ratio is not greater than one."
        ),
        "correctness": {
            "gpu_integer_cases": campaign["index_test"]["cases"],
            "gpu_integer_mismatches": campaign["index_test"]["mismatches"],
            "static_samples": len(static_rows),
            "nominal_passes": nominal_passes,
            "engineering_passes": effective_passes,
            "correctness_qualified": effective_passes == len(static_rows)
            and campaign["index_test"]["mismatches"] == 0,
            "identity_correction_sha256": sha256(identity_path),
        },
        "endpoint_performance": {
            "design": "ABBA",
            "baseline_ns_day": baseline,
            "candidate_ns_day": candidate,
            "candidate_over_baseline": endpoint_ratio,
            "change_percent": endpoint_change_pct,
            "promoted": endpoint_ratio > 1.0,
        },
        "diagnostic_stage_timing": {
            "claim_scope": "synchronized diagnostic only; not endpoint throughput",
            "baseline_ms": baseline_stage,
            "candidate_ms": candidate_stage,
            "ratios": campaign["stage_ratios"],
        },
        "decision": "REJECT_NO_ENDPOINT_GAIN",
        "production_modified": False,
        "next_action": "Profile and reduce current mature neighbor-search critical-path cost.",
    }
    decision_path = root / "decision.json"
    write_json(decision_path, decision)

    manifest = {
        "schema": "spiral.md.bounded-wrap-evidence-manifest/v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "root": str(root),
        "files": {
            name: sha256(root / name)
            for name in [
                "campaign.json",
                "build.json",
                "index-test.json",
                "contract.json",
                "canonical-static-identity-correction.json",
                "decision.json",
            ]
        },
    }
    write_json(root / "evidence-manifest.json", manifest)
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
