#!/bin/bash
# mpi_example: extend a finished run to a larger __Nt= from its final checkpoint (__final_checkpoint= 1; doc 12 §6.5).
#   1. uninterrupted run, Nt = 2 NT, nlevel + 1                                  (full2)
#   2. run Nt = NT with the final checkpoint, then restart with Nt = 2 NT, nlevel + 1 (same output/checkpoint dirs):
#      obs.h5 and every GS/GSigma<k>.h5 (except timings) bitwise equal to full2 (refining grid)
#   3. the NT checkpoint extended to Nt = 3 NT / 2, same nlevel (general grid): obs.h5 equal to an uninterrupted
#      3 NT / 2 run to 1e-6 (svdtol of the input 1e-10)
# MPI_LAUNCH (e.g. "srun -n 4 -c 2") runs every program through that launcher.
# usage: mpi_extend.sh MAIN_X H5FLAT WORKDIR INPUT
set -u
MAIN=$1; H5FLAT=$2; W=$3; IN=$4
LAUNCH=${MPI_LAUNCH:-}
rm -rf "$W"; mkdir -p "$W"; cd "$W"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
NT=$(awk '/^__Nt=/{print $2}' "$IN"); NL=$(awk '/^__nlevel=/{print $2}' "$IN")
# mkinp CHECKPOINT NT NLEVEL FINAL OUT
mkinp() {
  grep -v '^__stop_tstp=\|^__final_checkpoint=' "$IN" | sed -e "s/^__checkpoint=.*/__checkpoint=  $1/" \
    -e "s/^__Nt=.*/__Nt=  $2/" -e "s/^__nlevel=.*/__nlevel=  $3/" -e "s/^__time_limit=.*/__time_limit=  3600/" \
    -e "s/^__write_GS=.*/__write_GS=  true/" > "$5"
  echo "__final_checkpoint=  $4" >> "$5"
}
N2=$((2*NT)); N3=$((3*NT/2))
mkinp false $N2 $((NL+1)) 0 full2.inp; mkinp false $N3 $NL 0 full3.inp
mkinp false $NT $NL 1 piece.inp; mkinp true $N2 $((NL+1)) 0 ext2.inp; mkinp true $N3 $NL 0 ext3.inp
run() {   # run INPUT DIR
  mkdir -p "$2/out" "$2/chk"
  $LAUNCH "$MAIN" "$1" "$2/out/" "$2/chk/" >> "$2.log" 2>&1 || { echo "Main.x $1 in $2 failed"; tail -5 "$2.log"; exit 3; }
}
run full2.inp full2
run full3.inp full3
run piece.inp rst
grep -q "FINAL CHECKPOINT" rst.log || { echo "no final checkpoint written"; exit 1; }
cp -r rst rst3; cp rst.log rst3.log
run ext2.inp rst
grep -q "bitwise continuation" rst.log || { echo "extension NT -> 2NT not reported lossless"; grep extension rst.log; exit 1; }
OBS="/jxtnorm /jytnorm /Ekint /Navgt /jxt_iter /current_x /energy_band /energy_hf /energy_corr /energy_total /efield /energy_deposited"
"$H5FLAT" cmp full2/out/obs.h5 rst/out/obs.h5 0 $OBS || { echo "NT -> 2NT: obs.h5 differs"; exit 1; }
strip() { "$H5FLAT" dump "$1" | awk '/^DATASET/{skip = ($2 ~ /timing/)} !skip'; }
n=0
for f in full2/out/GS/GSigma*.h5; do
  g=rst/out/GS/$(basename "$f")
  cmp -s <(strip "$f") <(strip "$g") || { echo "NT -> 2NT: $(basename "$f") differs"; exit 1; }
  n=$((n+1))
done
[ $n -gt 0 ] || { echo "no GS output"; exit 1; }
echo "Nt=$NT -> $N2, nlevel+1: obs.h5 and $n GSigma files bitwise identical to the uninterrupted run"
run ext3.inp rst3
"$H5FLAT" cmp full3/out/obs.h5 rst3/out/obs.h5 1e-6 $OBS || { echo "NT -> 3NT/2 not accurate"; exit 1; }
if grep -q "Sanitizer" *.log; then echo "sanitizer report"; exit 1; fi
echo "Nt=$NT -> $N3: obs.h5 agrees with the uninterrupted run to 1e-6${LAUNCH:+ (launcher: $LAUNCH)}"
