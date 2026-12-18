#!/usr/bin/env python3
"""Ablate native ESP and full-list startup for the failed water NPT canary."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess


AUDIT = Path("/home/ubuntu/spiral-esp-audit")
SOURCE = (AUDIT / "crossclass-npt-dynamic-box-20261015-a/production-runs"
          / "water-seed-1-npt/spiral/spec.json")
RUNNER = AUDIT / "hardware-single-20260928/stable_eval_runner.py"
ROOT = Path(os.environ.get("SPIRAL_NPT_DIAG_ROOT", AUDIT / "npt-startup-diagnostic-20261015-a"))
CANDIDATE_LIB_DIR = os.environ.get("SPIRAL_NPT_CANDIDATE_LIB_DIR")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def option(command: list[str], name: str, value: str) -> None:
    index = command.index(name)
    command[index + 1] = value


def main() -> None:
    ROOT.mkdir(exist_ok=False)
    source = json.loads(SOURCE.read_text())
    result = {
        "schema": "spiral.md.npt-startup-diagnostic/v1", "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_spec_sha256": sha(SOURCE), "executor_sha256": sha(Path(__file__).resolve()),
        "arms": {},
    }
    arms = {
        "native-required-short": {"remove": ["SPIRAL_MD_GPU_FULL_LIST"],
                                  "native": True, "full_list": False,
                                  "stock_tpr": False},
        "pure-native": {"remove": ["SPIRAL_MD_GPU_FULL_LIST", "SPIRAL_GPU_SHORT_HERMITE",
                                     "SPIRAL_GPU_SHORT_RANGE", "SPIRAL_GPU_SHORT_RANGE_GENERAL",
                                     "SPIRAL_GPU_SHORT_SPECIALIZED", "SPIRAL_GPU_SHORT_TABLE_DUMP",
                                     "SPIRAL_GPU_GENERAL_EXPERIMENT"],
                        "native": True, "full_list": False, "stock_tpr": False},
        "full-list-p4": {"remove": ["SPIRAL_GPU_NATIVE", "SPIRAL_GPU_NATIVE_DIR"],
                         "native": False, "full_list": True, "stock_tpr": True},
    }
    for name, settings in arms.items():
        folder = ROOT / name
        folder.mkdir()
        spec = deepcopy(source)
        if CANDIDATE_LIB_DIR:
            candidate_library = Path(CANDIDATE_LIB_DIR) / "libgromacs.so.11.0.0"
            old_paths = spec["environment"].get("LD_LIBRARY_PATH", "")
            spec["environment"]["LD_LIBRARY_PATH"] = f"{CANDIDATE_LIB_DIR}:{old_paths}"
            spec["inputs"].append({"path": str(candidate_library),
                                   "sha256": sha(candidate_library)})
        command = spec["command"]
        option(command, "-deffnm", str(folder / "run"))
        option(command, "-nsteps", "100")
        option(command, "-resetstep", "10")
        if settings["stock_tpr"]:
            stock_tpr = (AUDIT / "crossclass-npt-dynamic-box-20261015-a/inputs"
                         / "water-seed-1-npt/stock.tpr")
            option(command, "-s", str(stock_tpr))
            spec["inputs"].append({"path": str(stock_tpr), "sha256": sha(stock_tpr)})
        for variable in settings["remove"]:
            spec["environment"].pop(variable, None)
        spec["environment"]["SPIRAL_GPU_NATIVE_DIR"] = str(folder) if settings["native"] else ""
        if not settings["native"]:
            spec["environment"].pop("SPIRAL_GPU_NATIVE_DIR", None)
        if settings["full_list"]:
            spec["environment"]["SPIRAL_GPU_SHORT_TABLE_DUMP"] = str(folder / "local-table.f32")
        expected = [folder / f"run.{suffix}" for suffix in ("log", "edr", "gro")]
        if settings["full_list"]:
            expected.append(folder / "local-table.f32")
        if settings["native"]:
            expected += [folder / "native-1.json", folder / "native-101.json"]
        spec.update({
            "task_id": f"spiral-npt-startup-{name}-v1008-a",
            "cwd": str(folder), "stdout_path": str(folder / "mdrun.stdout"),
            "stderr_path": str(folder / "mdrun.stderr"),
            "expected_outputs": [str(path) for path in expected],
        })
        spec["inputs"].append({"path": str(Path(__file__).resolve()),
                               "sha256": sha(Path(__file__).resolve())})
        spec_path = folder / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=2) + "\n")
        completed = subprocess.run(
            ["/usr/bin/python3", str(RUNNER), "--spec", str(spec_path),
             "--receipt", str(folder / "receipt.json")], timeout=600)
        receipt = json.loads((folder / "receipt.json").read_text())
        result["arms"][name] = {
            "status": receipt["status"], "exit_code": receipt.get("exit_code"),
            "receipt_sha256": sha(folder / "receipt.json"),
            "native": settings["native"], "full_list": settings["full_list"],
        }
        print(f"DIAGNOSTIC_ARM {name} {receipt['status']} rc={receipt.get('exit_code')}",
              flush=True)
    result["status"] = "DIAGNOSTIC_COMPLETE"
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (ROOT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["arms"]), flush=True)


if __name__ == "__main__":
    main()
