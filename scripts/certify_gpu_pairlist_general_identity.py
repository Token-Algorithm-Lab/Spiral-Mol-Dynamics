#!/usr/bin/env python3
"""Bind general GPU-pairlist results to the exact core and plugin artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import socket
import subprocess
from pathlib import Path


EXPECTED_CORE_SHA256 = "6bb2d31715b18629162cc885187a7daffba936944c991449d5a332962e575eb6"
EXPECTED_PAIRLIST_SHA256 = "02d6911f96d3b2e5280aff1fe2d946ebb63932cb3ad4fd53aa396a09862336e1"
ACTIVE_MARKER = "Spiral-MD general GPU full list active:"
FALLBACK_MARKER = "Spiral-MD general GPU full list fallback:"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_from_spec(spec: dict, basename: str) -> dict:
    matches = [item for item in spec["inputs"] if Path(item["path"]).name == basename]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {basename} input, found {len(matches)}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    output = args.output or root / "identity-sidecar.json"
    run_dirs = sorted(root.glob("native-short-static-*-mature-hermite-a"))
    arms = []

    for run_dir in run_dirs:
        report_path = run_dir / "report.json"
        if not report_path.is_file():
            raise RuntimeError(f"missing report: {report_path}")
        report = json.loads(report_path.read_text())
        for arm_name in ("charged", "zeroq"):
            spec_path = run_dir / f"{arm_name}.spec.json"
            stderr_path = run_dir / f"{arm_name}.stderr"
            spec = json.loads(spec_path.read_text())
            stderr = stderr_path.read_text(errors="replace")
            core = artifact_from_spec(spec, "libgromacs.so.11.0.0")
            pairlist = artifact_from_spec(spec, "libspiralpairlist-general.so")
            esp = [item for item in spec["inputs"] if Path(item["path"]).name.startswith("libspiralesp-")]
            if len(esp) != 1:
                raise RuntimeError(f"expected one ESP plugin input in {spec_path}")
            arms.append(
                {
                    "target": report["target_id"],
                    "arm": arm_name,
                    "task_id": spec["task_id"],
                    "core": core,
                    "pairlist_plugin": pairlist,
                    "esp_plugin": esp[0],
                    "active_count": stderr.count(ACTIVE_MARKER),
                    "fallback_count": stderr.count(FALLBACK_MARKER),
                    "spec_sha256": sha256(spec_path),
                    "stderr_sha256": sha256(stderr_path),
                    "report_sha256": sha256(report_path),
                }
            )

    core_paths = {arm["core"]["path"] for arm in arms}
    pairlist_paths = {arm["pairlist_plugin"]["path"] for arm in arms}
    if len(core_paths) != 1 or len(pairlist_paths) != 1:
        raise RuntimeError("runs do not bind to one core and one pairlist plugin")
    core_path = Path(next(iter(core_paths)))
    pairlist_path = Path(next(iter(pairlist_paths)))
    ldd = subprocess.run(
        ["ldd", str(core_path)], check=True, text=True, capture_output=True
    ).stdout.splitlines()
    ldd_spiral = [line.strip() for line in ldd if "spiral" in line.lower()]

    expected_arm_count = len(run_dirs) * 2
    checks = {
        "run_count_is_15": len(run_dirs) == 15,
        "arm_count_is_30": len(arms) == 30,
        "all_specs_bind_expected_core": all(
            arm["core"]["sha256"] == EXPECTED_CORE_SHA256 for arm in arms
        ),
        "all_specs_bind_expected_pairlist_plugin": all(
            arm["pairlist_plugin"]["sha256"] == EXPECTED_PAIRLIST_SHA256 for arm in arms
        ),
        "current_core_hash_matches": core_path.is_file()
        and sha256(core_path) == EXPECTED_CORE_SHA256,
        "current_pairlist_hash_matches": pairlist_path.is_file()
        and sha256(pairlist_path) == EXPECTED_PAIRLIST_SHA256,
        "each_arm_has_one_active_marker": all(arm["active_count"] == 1 for arm in arms),
        "no_arm_has_fallback_marker": all(arm["fallback_count"] == 0 for arm in arms),
        "ldd_resolves_pairlist_plugin": any(str(pairlist_path) in line for line in ldd_spiral),
    }
    if expected_arm_count != 30:
        checks["arm_count_is_30"] = False

    result = {
        "schema": "spiral.md.general-gpu-pairlist-identity-sidecar/v1",
        "status": "IDENTITY_PASS" if all(checks.values()) else "IDENTITY_FAIL",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "scope": "Identity binding for five-target static correctness campaign",
        "raw_reports_modified": False,
        "expected": {
            "core_sha256": EXPECTED_CORE_SHA256,
            "pairlist_plugin_sha256": EXPECTED_PAIRLIST_SHA256,
            "active_marker": ACTIVE_MARKER,
            "fallback_marker": FALLBACK_MARKER,
        },
        "checks": checks,
        "summary": {
            "run_count": len(run_dirs),
            "arm_count": len(arms),
            "active_count": sum(arm["active_count"] for arm in arms),
            "fallback_count": sum(arm["fallback_count"] for arm in arms),
            "targets": sorted({arm["target"] for arm in arms}),
        },
        "current_artifacts": {
            "core_path": str(core_path),
            "core_sha256": sha256(core_path),
            "pairlist_plugin_path": str(pairlist_path),
            "pairlist_plugin_sha256": sha256(pairlist_path),
            "ldd_spiral_lines": ldd_spiral,
        },
        "arms": arms,
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), **result["summary"], "status": result["status"]}, indent=2))
    if result["status"] != "IDENTITY_PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
