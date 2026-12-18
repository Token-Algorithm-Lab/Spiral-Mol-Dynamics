"""Record the downloaded author source and visible CPU/CUDA algorithm differences."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evidence/esp_author_audit"


def scan(filename, needle):
    return [i for i, line in enumerate((SOURCE / filename).read_text(encoding="utf-8").splitlines(), 1)
            if needle in line]


if __name__ == "__main__":
    findings = {
        "cpu_pswf_moduli": scan("esp-pme.cpp", "make_pswf_moduli("),
        "cpu_pswf_solve": scan("esp-pme_solve.cpp", "calc_exponentials_pswf("),
        "cuda_gaussian_solve": scan("esp-pme_solve.cu", "expf(-kernelParams.grid.ewaldFactor * m2k)"),
        "cuda_bspline_recurrence": scan("esp-pme_gpu_calculate_splines.cuh", "splineData[order - 1] = div * dr * splineData[order - 2]"),
        "cuda_order4_guard": scan("esp-pme_gpu_internal.cpp", "pme_order != 4 is not implemented"),
    }
    if not all(findings.values()):
        raise RuntimeError("Snapshot differs from audited source; manual review required")
    report = {
        "retrieved_date": "2026-09-23",
        "repository": "https://github.com/lu1and10/Ewald-Splitting-with-Prolates",
        "branch": "esp_dev", "commit": None,
        "identity_note": "Partial raw-file snapshot, identified by hashes; full clone failed. Not a commit-pinned complete checkout.",
        "findings": findings,
        "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(SOURCE.iterdir()) if p.is_file()},
        "decision": "Do not run this snapshot as validated GPU ESP. Build CPU reference and port/validate CUDA electrostatics first.",
        "engine_compiled": False, "force_validation_passed": False,
    }
    output = ROOT / "manifests/esp_author_audit.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(findings, indent=2))
