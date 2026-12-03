#!/bin/bash
# SC_extend.x (SC_example/SC_extend.cpp): continue a run on a longer time grid from its checkpoint (doc 12 §6.5).
#   1. nt = NT (input), checkpoint ck.h5
#   2. extension to 2 NT, nlevel + 1 (refining grid)  == uninterrupted 2 NT run, bitwise (all of the output except timings)
#   3. extension of the NT checkpoint to 3 NT / 2, same nlevel (general grid) ~ uninterrupted run (rho, G^R(t,0),
#      G^<(0,t), h(t) to 1e-5; svdtol of the input 1e-7)
#   4. refusal: extending the 2 NT checkpoint to a smaller nt fails with the library's message
# usage: sc_extend.sh SC_EXTEND_X H5FLAT WORKDIR INPUT PHI_H5
set -u
X=$1; H5FLAT=$2; W=$3; IN=$4; PHI=$5
rm -rf "$W"; mkdir -p "$W"; cd "$W"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
NT=$(awk '/^__nt=/{print $2}' "$IN"); NL=$(awk '/^__nlevel=/{print $2}' "$IN")
mk() { sed -e "s/^__nt=.*/__nt=  $1/" -e "s/^__nlevel=.*/__nlevel=  $2/" "$IN" > "$3"; }
mk $NT $NL n1.inp; mk $((2*NT)) $((NL+1)) n2.inp; mk $((3*NT/2)) $NL n3.inp; mk $((NT+NT/2)) $((NL+1)) bad.inp
run() { "$X" "$@" >> run.log 2>&1; local rc=$?; [ $rc -eq 0 ] || { echo "SC_extend.x $* failed ($rc)"; tail -5 run.log; exit 1; }; }
run n1.inp "$PHI" o1.h5 ck.h5
cp ck.h5 ck3.h5
run n2.inp "$PHI" u2.h5 cku2.h5          # uninterrupted 2 NT
run n2.inp "$PHI" e2.h5 ck.h5            # extension NT -> 2 NT
grep -q "bitwise continuation" run.log || { echo "extension NT -> 2NT not reported lossless"; grep Extension run.log; exit 1; }
# every dataset except the wall-clock timings must be identical
strip() { "$H5FLAT" dump "$1" | awk '/^DATASET/{skip = ($2 ~ /timing/)} !skip'; }
strip u2.h5 > u2.txt; strip e2.h5 > e2.txt
[ -s u2.txt ] && cmp -s u2.txt e2.txt || { echo "NT -> 2NT: output differs from the uninterrupted run"; diff u2.txt e2.txt | head; exit 1; }
echo "NT=$NT -> 2NT, nlevel+1: bitwise identical to the uninterrupted run ($(grep -c ^DATASET u2.txt) datasets)"
run n3.inp "$PHI" u3.h5 cku3.h5          # uninterrupted 3 NT / 2
run n3.inp "$PHI" e3.h5 ck3.h5           # extension NT -> 3 NT / 2
"$H5FLAT" cmp u3.h5 e3.h5 1e-5 /rho /G/R0 /G/L0 /hmf/data || { echo "NT -> 3NT/2 not accurate"; exit 1; }
echo "NT -> 3NT/2: agrees with the uninterrupted run to 1e-5"
# the checkpoint ck.h5 now ends at t = 2 NT - 1: a shorter grid must be refused with a message
"$X" bad.inp "$PHI" bad.h5 ck.h5 > bad.log 2>&1 && { echo "extension to a shorter grid was not refused"; exit 1; }
grep -q "violated" bad.log || { echo "refusal without the library message"; tail -3 bad.log; exit 1; }
if grep -q "Sanitizer" run.log bad.log; then echo "sanitizer report"; exit 1; fi
echo "refusal OK: $(grep -m1 violated bad.log | cut -c1-160)"
