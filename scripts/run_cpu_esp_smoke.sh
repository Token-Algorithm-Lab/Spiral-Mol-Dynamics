#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ubuntu/spiral-esp-audit
GMX=$ROOT/build-cpu/bin/gmx
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4
export GMXLIB=$ROOT/author-filtered/share/top
OUT=$ROOT/runs/water-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
cd "$OUT"
cp "$ROOT/esp_water_smoke.top" water.top
cp "$ROOT/esp_cpu_smoke.mdp" water.mdp
"$GMX" --version > version.txt 2>&1
"$GMX" solvate -cs spc216.gro -box 3 3 3 -o solvated.gro -p water.top > solvate.log 2>&1
"$GMX" grompp -f "$ROOT/esp_water_em.mdp" -c solvated.gro -p water.top -o em.tpr > em-grompp.log 2>&1
nice -n 10 "$GMX" mdrun -s em.tpr -deffnm em -ntmpi 1 -ntomp 4 -nb cpu -pme cpu -pin off > em.stdout 2>&1
cp em.gro water.gro
"$GMX" grompp -f water.mdp -c water.gro -p water.top -o water.tpr > grompp.log 2>&1
nice -n 10 "$GMX" mdrun -s water.tpr -deffnm water -ntmpi 1 -ntomp 4 \
    -nb cpu -pme cpu -bonded cpu -update cpu -pin off -notunepme > mdrun.stdout 2>&1
printf 'System\n' | "$GMX" traj -s water.tpr -f water.trr -of forces.xvg -fp > forces.log 2>&1
printf 'Potential\nTemperature\n0\n' | "$GMX" energy -f water.edr -o thermo.xvg > energy.log 2>&1
sha256sum "$GMX" water.tpr water.gro water.top water.mdp > sha256.txt
echo "COMPLETE $OUT"
