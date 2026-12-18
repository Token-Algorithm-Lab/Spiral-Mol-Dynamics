"""Summarize traced GPU intervals without treating API waits as GPU costs."""

import argparse
import json
import sqlite3
from pathlib import Path


def union_ns(intervals):
    total = 0
    end = None
    for start, stop in sorted(intervals):
        if end is None or start > end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = stop if end is None else max(end, stop)
    return total


def summarize(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        records = {}
        for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if table in tables:
                records[table] = list(db.execute(f'SELECT start, end FROM "{table}"'))
        kernels = records.get("CUPTI_ACTIVITY_KIND_KERNEL", [])
        if not kernels:
            raise RuntimeError("No GPU kernels captured; this is not a valid CUDA timeline")
        first = min(start for start, _ in kernels)
        last = max(stop for _, stop in kernels)
        clipped = {
            table: [(max(start, first), min(stop, last)) for start, stop in rows
                    if stop > first and start < last]
            for table, rows in records.items()
        }
        busy = union_ns([item for rows in clipped.values() for item in rows])
        result = {
            "scope": "first through last kernel; includes startup and finalization kernels",
            "span_s": (last - first) / 1e9,
            "gpu_activity_union_s": busy / 1e9,
            "uncovered_s": (last - first - busy) / 1e9,
            "caution": "Uncovered time is not automatically CPU kinetic-energy overhead. Kernel sums overlap across streams.",
            "activities": {table: {"count": len(rows), "sum_s": sum(b-a for a, b in rows)/1e9,
                                   "union_s": union_ns(rows)/1e9} for table, rows in clipped.items()},
        }
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            result["memcpy_by_kind"] = [dict(zip(("copy_kind", "count", "bytes", "sum_s", "max_s"), row))
                for row in db.execute("SELECT copyKind, count(*), sum(bytes), sum(end-start)/1e9, max(end-start)/1e9 FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind")]
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            waits = list(db.execute("SELECT r.start, r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id WHERE s.value='cudaEventSynchronize' OR s.value GLOB 'cudaEventSynchronize_v[0-9]*'"))
            gpu = [item for rows in records.values() for item in rows]
            wait_ns = union_ns(waits)
            overlap_ns = wait_ns + union_ns(gpu) - union_ns(waits + gpu)
            result["event_sync"] = {
                "count": len(waits), "union_s": wait_ns / 1e9,
                "overlap_with_gpu_activity_s": overlap_ns / 1e9,
                "fraction_overlapping_gpu_activity": overlap_ns / wait_ns if wait_ns else None,
                "caution": "Temporal overlap, not proof of event dependency or recoverable speedup.",
            }
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite")
    parser.add_argument("--output")
    args = parser.parse_args()
    report = json.dumps(summarize(args.sqlite), indent=2)
    if args.output:
        Path(args.output).write_text(report + "\n", encoding="utf-8")
    print(report)
