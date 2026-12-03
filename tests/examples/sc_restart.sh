#!/bin/bash
# SC_example checkpoint / restart (SC.cpp with a 4th argument checkpoint.h5; SC_checkpoint.hpp):
#   1. a run split by __stop_tstp= (exit code 99, checkpoint) and restarted twice equals the uninterrupted run bitwise
#   2. a truncated run (__nt_stop=) continued to __nt= from its final checkpoint equals the uninterrupted run bitwise
#   3. the checkpoint of a complete SC.x run (after its last step, before the flush) continued by SC_extend.x on
#      2 nt / nlevel+1 equals an uninterrupted SC_extend.x run bitwise, and its G (rho, G^R(t,0), G^<(0,t), h) equals
#      that of an uninterrupted SC.x run with the doubled nt
# Compared: every dataset except wall-clock ones (timings, diag/step_seconds, diag/n_restarts).
# usage: sc_restart.sh SC_X SC_EXTEND_X H5FLAT WORKDIR INPUT PHI_H5
set -u
SC=$1; EXT=$2; H5FLAT=$3; W=$4; IN=$5; PHI=$6
rm -rf "$W"; mkdir -p "$W"; cd "$W"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
NT=$(awk '/^__nt=/{print $2}' "$IN"); NL=$(awk '/^__nlevel=/{print $2}' "$IN")
grep -v '^__stop_tstp=\|^__nt_stop=' "$IN" > full.inp
{ cat full.inp; echo "__stop_tstp=  $((NT/4))"; } > pA.inp
{ cat full.inp; echo "__stop_tstp=  $((NT/2))"; } > pB.inp
{ cat full.inp; echo "__nt_stop=  $((3*NT/4))"; } > trunc.inp
sed -e "s/^__nt=.*/__nt=  $((2*NT))/" -e "s/^__nlevel=.*/__nlevel=  $((NL+1))/" full.inp > n2.inp
fail() { echo "FAIL: $*"; exit 1; }
run() {   # run EXPECTED_RC PROGRAM ARGS...
  local want=$1; shift
  "$@" >> run.log 2>&1; local rc=$?
  [ $rc -eq $want ] || { tail -5 run.log; fail "$(basename "$1") ${*:2} returned $rc (expected $want)"; }
}
strip() { "$H5FLAT" dump "$1" | awk '/^DATASET/{skip = ($2 ~ /timing|step_seconds|n_restarts|wall/)} !skip'; }
same() {  # same A B LABEL
  strip "$1" > a.txt; strip "$2" > b.txt
  [ -s a.txt ] && cmp -s a.txt b.txt || { diff a.txt b.txt | head -5; fail "$3: $1 and $2 differ"; }
  echo "PASS $3 (bitwise, $(grep -c ^DATASET a.txt) datasets)"
}
run 0 "$SC" full.inp full.h5 "$PHI"
run 99 "$SC" pA.inp pc.h5 "$PHI" ck.h5
run 99 "$SC" pB.inp pc.h5 "$PHI" ck.h5
run 0 "$SC" full.inp pc.h5 "$PHI" ck.h5
same full.h5 pc.h5 "stop/restart x2"
run 0 "$SC" trunc.inp tr.h5 "$PHI" ckt.h5
run 0 "$SC" full.inp tr.h5 "$PHI" ckt.h5
same full.h5 tr.h5 "__nt_stop + continuation"
# ck.h5 now holds the final checkpoint of the complete run (t = nt-1, before the flush)
run 0 "$EXT" n2.inp "$PHI" u2.h5 cku2.h5            # uninterrupted SC_extend.x, 2 nt
run 0 "$EXT" n2.inp "$PHI" e2.h5 ck.h5              # SC.x checkpoint -> SC_extend.x, 2 nt
grep -q "bitwise continuation" run.log || fail "SC.x checkpoint -> SC_extend.x not reported lossless"
same u2.h5 e2.h5 "SC.x checkpoint -> SC_extend.x (2 nt, nlevel+1)"
run 0 "$SC" n2.inp full2.h5 "$PHI"
"$H5FLAT" cmp full2.h5 e2.h5 0 /rho /G/R0 /G/L0 /hmf/data || fail "SC_extend.x continuation differs from SC.x (2 nt)"
echo "PASS SC.x checkpoint -> SC_extend.x equals an uninterrupted SC.x run (rho, G^R(t,0), G^<(0,t), h)"
grep -q "Sanitizer" run.log && fail "sanitizer report"
exit 0
