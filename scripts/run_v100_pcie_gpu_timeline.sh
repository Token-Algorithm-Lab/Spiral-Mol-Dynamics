#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ubuntu/spiral-fcrn-profile-20260923
GMX=$ROOT/opt/gromacs-2026.3-cuda/bin/gmx
NSYS=${NSYS:-/usr/local/cuda-12.3/bin/nsys}
TPR=$ROOT/Spiral-Mol-Dynamics-smoke/artifacts/fcrn_gromacs/native_6c97_ab_gmx/nvt_50k.tpr
export LD_LIBRARY_PATH="$ROOT/envs/gromacs-2026-cuda/lib:$ROOT/opt/gromacs-2026.3-cuda/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
unset GMX_CUDA_GRAPH GMX_SPIRAL_TRACE_GPU_STATE GMX_SPIRAL_TRACE_VELOCITY_CALLSITE GMX_SPIRAL_SKIP_NS_VELOCITY_D2H
OUT=$ROOT/runs/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
cd "$OUT"
exec > >(tee run.log) 2>&1
date -u
nvidia-smi > gpu-before.txt
"$GMX" --version > gromacs-version.txt 2>&1
"$NSYS" --version > nsys-version.txt 2>&1
sha256sum "$GMX" "$TPR" > input-sha256.txt
check_idle() {
    local processes
    processes=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$processes" ]]; then
        echo "GPU 0 occupied; stopping without starting another run: $processes"
        exit 75
    fi
}
ARGS=(-s "$TPR" -ntmpi 1 -ntomp 8 -nb gpu -pme gpu -bonded gpu -update gpu -pin on)
check_idle
"$GMX" mdrun "${ARGS[@]}" -deffnm baseline -nsteps 50000 > baseline.stdout 2>&1
check_idle
# Profiling perturbs runtime: use this run only for attribution, not throughput.
"$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --force-overwrite=false -o timeline \
    "$GMX" mdrun "${ARGS[@]}" -deffnm traced -nsteps 5000 > profile.stdout 2>&1
"$NSYS" stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum \
    --format csv timeline.nsys-rep > summary.csv 2> stats.stderr
# stats exports the report to SQLite before querying it.
test -s timeline.sqlite
nvidia-smi > gpu-after.txt
date -u
echo "COMPLETE $OUT"
