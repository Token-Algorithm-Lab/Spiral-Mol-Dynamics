#!/usr/bin/env bash
set -euo pipefail

GMX=/home/ubuntu/build/gromacs-2026.3-cuda/bin/gmx
WORK=/home/ubuntu/Spiral-Mol-Dynamics-smoke/artifacts/fcrn_gromacs/native_6c97_ab_gmx
cd "$WORK"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export GMX_SPIRAL_TRACE_GPU_STATE=1
export GMX_SPIRAL_SKIP_NS_VELOCITY_D2H=1

cp nvt_50k.mdp nvt_50k_skip_ns_velocity_d2h.mdp
"$GMX" grompp \
  -f nvt_50k_skip_ns_velocity_d2h.mdp \
  -c em.gro \
  -r em.gro \
  -p topol.top \
  -o nvt_50k_skip_ns_velocity_d2h.tpr \
  -maxwarn 2 \
  > grompp_nvt_50k_skip_ns_velocity_d2h.log 2>&1

start=$(date +%s)
/usr/bin/time -f "%e" -o nvt_50k_skip_ns_velocity_d2h.time "$GMX" mdrun \
  -deffnm nvt_50k_skip_ns_velocity_d2h \
  -ntmpi 1 -ntomp "$OMP_NUM_THREADS" \
  -nb gpu -pme gpu -bonded gpu -update gpu -pin on \
  > mdrun_nvt_50k_skip_ns_velocity_d2h.stdout 2>&1
end=$(date +%s)

nsday=$(awk '/Performance:/ {print $2}' nvt_50k_skip_ns_velocity_d2h.log | tail -1)
wall=$(awk '/^               Core t / {getline; print $3}' nvt_50k_skip_ns_velocity_d2h.log | tail -1)

cat > gromacs_6c97_native_50k_skip_ns_velocity_d2h_receipt.json <<JSON
{
  "case": "nvt_50k_skip_ns_velocity_d2h",
  "steps": 50000,
  "simulated_ns": 0.1,
  "outer_wall_s": $((end - start)),
  "gromacs_log_wall_s": ${wall:-null},
  "gromacs_log_ns_per_day": ${nsday:-null},
  "binary": "$GMX",
  "trace_env": "GMX_SPIRAL_TRACE_GPU_STATE=1",
  "optimization_env": "GMX_SPIRAL_SKIP_NS_VELOCITY_D2H=1"
}
JSON
