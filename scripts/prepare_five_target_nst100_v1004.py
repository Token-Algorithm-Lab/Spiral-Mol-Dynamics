#!/usr/bin/env python3
"""Build hash-closed P6/nstlist=100 performance TPRs on V100-4."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


HOME = Path("/home/ubuntu")
SOURCE = HOME / "spiral-md-targets/five-target-throughput-p6-0p16-20261003-a"
OUTPUT = HOME / "spiral-md-targets/five-target-throughput-p6-0p16-nst100-20261015-a"
RELEASE = HOME / "spiral-esp-audit/spiral-md-release-rebuild-20261011-a"
GMX = RELEASE / "build/bin/gmx"
TARGETS = ("3ptb", "1s3v", "1of6", "1hsg", "9nwy")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def one_path(paths: list[Path], suffix: str) -> Path:
    matches = [path for path in paths if str(path).endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {suffix} path, found {matches}")
    return matches[0]


def setting(text: str, name: str) -> str:
    match = re.search(rf"^\s*{re.escape(name)}\s*=\s*(\S+)", text, re.MULTILINE)
    if not match:
        raise RuntimeError(f"missing {name} in gmx dump")
    return match.group(1)


def main() -> None:
    if OUTPUT.exists():
        raise RuntimeError(f"output already exists: {OUTPUT}")
    OUTPUT.mkdir()
    env = {
        **os.environ,
        "GMX_MAXBACKUP": "-1",
        "LD_LIBRARY_PATH": ":".join(
            [
                "/usr/local/cuda-12.3/lib64",
                str(RELEASE / "build/lib"),
                "/home/ubuntu/miniconda3/pkgs/fftw-3.3.11-nompi_h3b011a4_100/lib",
            ]
        ),
    }
    state = {
        "schema": "spiral.md.five-target-p6-nst100-inputs/v1",
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(SOURCE),
        "output_root": str(OUTPUT),
        "gmx": {"path": str(GMX), "sha256": sha256(GMX)},
        "targets": [],
    }
    try:
        for target in TARGETS:
            source_dir = SOURCE / f"formal-{target}"
            audit_path = source_dir / "throughput-audit.json"
            audit = json.loads(audit_path.read_text())
            input_paths = [Path(path) for path in audit["input_sha256"]]
            coordinate = one_path(input_paths, "/seed1/nvt.gro")
            topology = one_path(input_paths, "/system.top")
            source_mdp = next(source_dir.glob("*-throughput-p6-0p16.mdp"))
            target_dir = OUTPUT / target
            target_dir.mkdir()
            mdp = source_mdp.read_text()
            modified, count = re.subn(
                r"(?m)^\s*nstlist\s*=\s*20\s*$", "nstlist = 100", mdp
            )
            if count != 1:
                raise RuntimeError(f"expected one nstlist=20 line for {target}, got {count}")
            output_mdp = target_dir / f"{target}-p6-0p16-nst100.mdp"
            output_tpr = target_dir / f"{target}-p6-0p16-nst100.tpr"
            mdout = target_dir / "mdout.mdp"
            log = target_dir / "grompp.log"
            output_mdp.write_text(modified)
            command = [
                str(GMX),
                "grompp",
                "-f",
                str(output_mdp),
                "-c",
                str(coordinate),
                "-p",
                str(topology),
                "-o",
                str(output_tpr),
                "-po",
                str(mdout),
                "-maxwarn",
                "2",
            ]
            completed = subprocess.run(command, env=env, text=True, capture_output=True)
            log.write_text(completed.stdout + completed.stderr)
            if completed.returncode != 0:
                raise RuntimeError(f"grompp failed for {target}: {completed.returncode}")
            dump = subprocess.run(
                [str(GMX), "dump", "-s", str(output_tpr)],
                env=env,
                text=True,
                capture_output=True,
                check=True,
            ).stdout
            observed = {
                "nstlist": int(setting(dump, "nstlist")),
                "pme_order": int(setting(dump, "pme-order")),
                "fourierspacing_nm": float(setting(dump, "fourierspacing")),
                "rlist_nm": float(setting(dump, "rlist")),
                "rcoulomb_nm": float(setting(dump, "rcoulomb")),
                "rvdw_nm": float(setting(dump, "rvdw")),
            }
            if observed["nstlist"] != 100 or observed["pme_order"] != 6:
                raise RuntimeError(f"unexpected settings for {target}: {observed}")
            state["targets"].append(
                {
                    "target": target,
                    "source_audit": {"path": str(audit_path), "sha256": sha256(audit_path)},
                    "source_mdp": {"path": str(source_mdp), "sha256": sha256(source_mdp)},
                    "coordinate": {"path": str(coordinate), "sha256": sha256(coordinate)},
                    "topology": {"path": str(topology), "sha256": sha256(topology)},
                    "output_mdp": {"path": str(output_mdp), "sha256": sha256(output_mdp)},
                    "output_tpr": {"path": str(output_tpr), "sha256": sha256(output_tpr)},
                    "observed": observed,
                    "grompp_log_sha256": sha256(log),
                }
            )
        state["status"] = "INPUTS_READY"
        state["completed_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        state["status"] = "FAILED"
        state["error"] = repr(error)
        raise
    finally:
        (OUTPUT / "manifest.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
