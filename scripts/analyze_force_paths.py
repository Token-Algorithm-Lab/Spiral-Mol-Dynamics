"""Compare per-step force completion times; not a causal critical-path proof."""
import argparse
import json
import sqlite3
import statistics
from pathlib import Path


def describe(values):
    values = sorted(values)
    return {"mean_us": statistics.mean(values) / 1000,
            "median_us": statistics.median(values) / 1000,
            "p95_us": values[int(0.95 * (len(values)-1))] / 1000}


def analyze(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT k.start,k.end,s.value,k.streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id ORDER BY k.start").fetchall()
    nb = [r for r in rows if "nbnxn_kernel_Elec" in r[2]]
    pme = [r for r in rows if "pme_gather_kernel" in r[2]]
    update = [r for r in rows if "leapFrogKernel" in r[2]]
    if not (len(nb) == len(pme) == len(update)) or len(nb) < 202:
        raise ValueError("Cannot align one nonbonded/gather/update kernel per step")
    if not all(max(n[1], p[1]) <= u[0] for n, p, u in zip(nb, pme, update)):
        raise ValueError("Completion ordering contradicts step alignment")
    # Exclude startup and the final output step, retaining pair-search steps.
    aligned = list(zip(nb, pme, update))[100:-1]
    delta = [n[1] - p[1] for n, p, _ in aligned]
    result = {
        "total_aligned_steps": len(nb), "analyzed_steps": len(aligned),
        "scope": "Drop first 100 steps and final step; ordinal alignment checked against integration start",
        "nb_finishes_after_pme_fraction": sum(d > 0 for d in delta) / len(delta),
        "nb_end_minus_pme_end": describe(delta),
        "nonbonded_duration": describe([n[1]-n[0] for n, _, _ in aligned]),
        "later_force_end_to_update_start": describe([u[0]-max(n[1],p[1]) for n,p,u in aligned]),
        "nb_tail_after_pme_end_sum_s": sum(max(0,n[1]-max(n[0],p[1])) for n,p,_ in aligned)/1e9,
        "caution": "Observed ordering/tail, not achievable speedup. Stream dependencies, bonded work and force reduction remain.",
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = json.dumps(analyze(args.sqlite), indent=2)
    Path(args.output).write_text(report + "\n", encoding="utf-8")
    print(report)
