#!/usr/bin/env python3
"""Run the formal five-target ABBA with P6/nstlist=100 TPRs."""

from pathlib import Path

import benchmark_gpu_pairlist_general_five_target_v1008 as benchmark


PORT = Path("/home/ubuntu/spiral-esp-audit/spiral-md-gpu-pairlist-port-20261015-v1008-a")
benchmark.INPUTS = PORT / "five-target-performance-inputs-nst100"
benchmark.ROOT = PORT / "five-target-performance-nst100-abba-a"


if __name__ == "__main__":
    benchmark.main()
