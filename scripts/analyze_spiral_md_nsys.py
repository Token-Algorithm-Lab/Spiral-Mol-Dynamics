"""Inspect GPU idle gaps immediately before GROMACS pair-list sorting kernels."""
import argparse
import json
import sqlite3
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    database = sqlite3.connect(f"file:{args.sqlite}?mode=ro", uri=True)
    tables = {row[0] for row in database.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    required = {"CUPTI_ACTIVITY_KIND_KERNEL", "StringIds"}
    if not required <= tables:
        raise RuntimeError(f"Missing Nsight tables: {required - tables}")
    columns = {row[1] for row in database.execute(
        "PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    name_column = "demangledName" if "demangledName" in columns else "shortName"
    kernels = list(database.execute(
        f"SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        f"JOIN StringIds s ON s.id=k.{name_column} ORDER BY k.start"))
    markers = [(start, end) for start, end, name in kernels
               if "nbnxnKernelBucketSciSort" in name]
    if not markers:
        raise RuntimeError("Pair-list GPU sort markers not found")
    activities = [(start, end) for start, end, _ in kernels]
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if table in tables:
            activities.extend(database.execute(f"SELECT start, end FROM {table}"))
    activities.sort()
    gaps = []
    prior_end = 0
    activity_index = 0
    for marker_start, _ in markers:
        while activity_index < len(activities) and activities[activity_index][0] < marker_start:
            prior_end = max(prior_end, activities[activity_index][1])
            activity_index += 1
        gaps.append(max(0, marker_start - prior_end) / 1e6)
    # Drop the first/last search boundaries where initialization and final I/O distort gaps.
    interior = gaps[1:-1]
    merged = []
    for start, end in activities:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    first_marker, last_marker = markers[0][0], markers[-1][0]
    idle = [(left_end, right_start) for (_, left_end), (right_start, _) in zip(merged, merged[1:])
            if right_start > first_marker and left_end < last_marker]
    largest_idle = sorted(idle, key=lambda item: item[1] - item[0], reverse=True)[:25]
    idle_ms = [(end - start) / 1e6 for start, end in idle]
    per_pairlist_interval = []
    for (left, _), (right, _) in zip(markers, markers[1:]):
        interval_idle = sum(max(0, min(end, right) - max(start, left))
                            for start, end in idle) / 1e6
        per_pairlist_interval.append({"elapsed_ms": round((right - left) / 1e6, 3),
                                      "gpu_idle_ms": round(interval_idle, 3)})
    result = {"pairlist_sort_markers": len(markers),
              "preceding_gpu_idle_gap_ms": [round(value, 3) for value in gaps],
              "interior_median_ms": statistics.median(interior),
              "interior_min_ms": min(interior), "interior_max_ms": max(interior),
              "all_gpu_idle_gaps_over_5ms": sum(value > 5 for value in idle_ms),
              "pairlist_interval_median_elapsed_ms": statistics.median(
                  row["elapsed_ms"] for row in per_pairlist_interval[1:-1]),
              "pairlist_interval_median_gpu_idle_ms": statistics.median(
                  row["gpu_idle_ms"] for row in per_pairlist_interval[1:-1]),
              "pairlist_intervals": per_pairlist_interval,
              "largest_gpu_idle_gaps_ms": [
                  {"duration": round((end - start) / 1e6, 3),
                   "start_after_first_sort": round((start - first_marker) / 1e6, 3),
                   "end_after_first_sort": round((end - first_marker) / 1e6, 3)}
                  for start, end in largest_idle],
              "kernel_count": len(kernels),
              "activity_tables_used": sorted(tables & {
                  "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY",
                  "CUPTI_ACTIVITY_KIND_MEMSET"})}
    serialized = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
