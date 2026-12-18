#!/usr/bin/env bash
set -euo pipefail

GMX=/home/ubuntu/opt/gromacs-2026.3-cuda/bin/gmx
WORK=/home/ubuntu/Spiral-Mol-Dynamics-smoke/artifacts/fcrn_gromacs/native_6c97_ab_gmx
cd "$WORK"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

make_mdp() {
  local name="$1"
  local tcoupl="$2"
  local comm_mode="$3"
  local nstcalcenergy="$4"
  local nsttcouple="$5"

  cp nvt_50k.mdp "${name}.mdp"
  if grep -q '^tcoupl' "${name}.mdp"; then
    sed -i "s/^tcoupl.*/tcoupl                  = ${tcoupl}/" "${name}.mdp"
  else
    printf '\ntcoupl                  = %s\n' "$tcoupl" >> "${name}.mdp"
  fi
  if grep -q '^comm-mode' "${name}.mdp"; then
    sed -i "s/^comm-mode.*/comm-mode               = ${comm_mode}/" "${name}.mdp"
  else
    printf 'comm-mode               = %s\n' "$comm_mode" >> "${name}.mdp"
  fi
  if grep -q '^nstcalcenergy' "${name}.mdp"; then
    sed -i "s/^nstcalcenergy.*/nstcalcenergy           = ${nstcalcenergy}/" "${name}.mdp"
  else
    printf 'nstcalcenergy           = %s\n' "$nstcalcenergy" >> "${name}.mdp"
  fi
  if [[ "$tcoupl" != "no" ]]; then
    if grep -q '^nsttcouple' "${name}.mdp"; then
      sed -i "s/^nsttcouple.*/nsttcouple              = ${nsttcouple}/" "${name}.mdp"
    else
      printf 'nsttcouple              = %s\n' "$nsttcouple" >> "${name}.mdp"
    fi
  fi
}

run_case() {
  local name="$1"
  local tcoupl="$2"
  local comm_mode="$3"
  local nstcalcenergy="$4"
  local nsttcouple="$5"

  make_mdp "$name" "$tcoupl" "$comm_mode" "$nstcalcenergy" "$nsttcouple"
  "$GMX" grompp -f "${name}.mdp" -c em.gro -r em.gro -p topol.top -o "${name}.tpr" -maxwarn 2 > "grompp_${name}.log" 2>&1

  local start end outer
  start=$(date +%s)
  /usr/bin/time -f '%e' -o "${name}.time" "$GMX" mdrun \
    -deffnm "$name" \
    -ntmpi 1 -ntomp "$OMP_NUM_THREADS" \
    -nb gpu -pme gpu -bonded gpu -update gpu -pin on \
    > "mdrun_${name}.stdout" 2>&1
  end=$(date +%s)
  outer=$((end - start))

  local nsday wall wait_state neighbor launch_pp pme_mesh total
  nsday=$(awk '/Performance:/ {print $2}' "${name}.log" | tail -1)
  wall=$(awk '/^               Core t / {getline; print $3}' "${name}.log" | tail -1)
  wait_state=$(awk '/Wait GPU state copy/ {print $5}' "${name}.log" | tail -1)
  neighbor=$(awk '/Neighbor search/ {print $4}' "${name}.log" | tail -1)
  launch_pp=$(awk '/Launch PP GPU ops/ {print $6}' "${name}.log" | tail -1)
  pme_mesh=$(awk '/PME GPU mesh/ {print $5}' "${name}.log" | tail -1)
  total=$(awk '/^Total/ {print $2}' "${name}.log" | tail -1)

  cat > "${name}_receipt.json" <<EOF
{
  "case": "${name}",
  "steps": 50000,
  "simulated_ns": 0.1,
  "tcoupl": "${tcoupl}",
  "comm_mode": "${comm_mode}",
  "nstcalcenergy": ${nstcalcenergy},
  "nsttcouple": ${nsttcouple},
  "outer_wall_s": ${outer},
  "gromacs_log_wall_s": ${wall:-null},
  "gromacs_log_ns_per_day": ${nsday:-null},
  "timing_s": {
    "neighbor_search": ${neighbor:-null},
    "launch_pp_gpu_ops": ${launch_pp:-null},
    "pme_gpu_mesh": ${pme_mesh:-null},
    "wait_gpu_state_copy": ${wait_state:-null},
    "total": ${total:-null}
  },
  "gpu": "${CUDA_VISIBLE_DEVICES}"
}
EOF
}

date -u > gromacs_sync_diagnostics_started.txt
run_case diag_nve_defaultcomm_50k no Linear 100 100
run_case diag_nvt_no_comm_50k V-rescale None 100 100
run_case diag_nve_no_comm_50k no None 100 100
run_case diag_nvt_sparse_host_50k V-rescale None 50000 50000
date -u > gromacs_sync_diagnostics_finished.txt
