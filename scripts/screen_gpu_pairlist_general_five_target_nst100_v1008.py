#!/usr/bin/env python3
"""Run the general-pairlist five-target screen with P6/nstlist=100 TPRs."""

from pathlib import Path

import screen_gpu_pairlist_general_five_target_v1008 as screen


PORT = Path("/home/ubuntu/spiral-esp-audit/spiral-md-gpu-pairlist-port-20261015-v1008-a")
screen.INPUTS = PORT / "five-target-performance-inputs-nst100"
screen.ROOT = PORT / "five-target-performance-nst100-screen-a"


if __name__ == "__main__":
    screen.main()
