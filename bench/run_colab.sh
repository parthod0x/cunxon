#!/usr/bin/env bash
# =============================================================================
#  run_colab.sh  --  determinism-aware equivalence gate + perf benchmark.
#
#  cuNxon uses floating-point atomicAdd (non-associative) so it is NOT
#  bit-reproducible: two runs of the SAME binary can differ. So we measure the
#  engine's own run-to-run NOISE FLOOR (base vs base) and verify the refactor's
#  divergence from base (base vs ref) is no larger than that floor, across a
#  horizon sweep. Equivalent <=> refactor adds no divergence beyond the engine's
#  intrinsic nondeterminism.
#
#  Run from the fork repo root. Override arch:  ARCH=80 ./bench/run_colab.sh
# =============================================================================
set -euo pipefail

ARCH="${ARCH:-75}"
STEPS_BENCH="${STEPS_BENCH:-800}"
SPHERES_BENCH="${SPHERES_BENCH:-1 2 4 8}"
TMP="$(mktemp -d)"
cp bench/equiv_bench.cu "$TMP/eb.cu"

git rev-parse -q --verify refactor >/dev/null 2>&1 || git tag refactor HEAD
if ! git rev-parse -q --verify baseline >/dev/null 2>&1; then
  git tag baseline "$(git log --reverse --format=%H | head -1)"
fi

echo "== worktrees =="
rm -rf "$TMP/wt-base" "$TMP/wt-ref"
git worktree add -f "$TMP/wt-base" baseline >/dev/null
git worktree add -f "$TMP/wt-ref"  refactor >/dev/null

build_lib() {  # $1=srcdir $2=buildtype -> echoes lib path
  local bdir="$1/b_$2"
  cmake -S "$1" -B "$bdir" -DCMAKE_BUILD_TYPE="$2" \
        -DCUNXON_CUDA_ARCH="$ARCH" -DCUNXON_BUILD_TESTS=OFF \
        -DCUNXON_BUILD_EXAMPLES=OFF -DCUNXON_BUILD_SHARED=OFF >/dev/null 2>&1
  cmake --build "$bdir" -j --target cunxon_static >/dev/null 2>&1
  echo "$bdir/libcunxon_static.a"
}
compile_driver() { nvcc -std=c++14 -O2 -arch="sm_${ARCH}" -I"$1/include" \
                        "$TMP/eb.cu" "$2" -lcurand -o "$3"; }

cmp_py() {  # $1=A $2=B(base noise) $3=C(ref) -> prints metrics, returns 0 if ok
python3 - "$1" "$2" "$3" <<'PY'
import numpy as np, sys, struct
def load(p):
    b=open(p,'rb').read(); n=struct.unpack_from('<i',b,0)[0]
    U=np.frombuffer(b,dtype='<f4',count=n,offset=4).astype(np.float64)
    e=struct.unpack_from('<d',b,4+4*n)[0]; return U,e
A,eA=load(sys.argv[1]); B,eB=load(sys.argv[2]); C,eC=load(sys.argv[3])
nf=float(np.max(np.abs(A-B))); rd=float(np.max(np.abs(A-C)))
scale=float(np.max(np.abs(A)))+1e-30
enf=abs(eA-eB); erd=abs(eA-eC)
ok = (rd <= 4*nf + 1e-6*scale) and (erd <= 4*enf + 1e-6*abs(eA) + 1e-9)
print(f"    base|base noise floor : maxDU={nf:.3e}  dE={enf:.3e}")
print(f"    base|ref  refactor    : maxDU={rd:.3e}  dE={erd:.3e}   (|U| scale={scale:.3e})")
print("    => EQUIVALENT (refactor within engine noise)" if ok else "    => DIVERGENT (refactor exceeds noise)")
sys.exit(0 if ok else 1)
PY
}

echo "== EQUIVALENCE GATE (RelWithDebInfo = prec-div; noise-floor method) =="
lib_base_eq="$(build_lib "$TMP/wt-base" RelWithDebInfo)"
lib_ref_eq="$(build_lib  "$TMP/wt-ref"  RelWithDebInfo)"
compile_driver "$TMP/wt-base" "$lib_base_eq" "$TMP/eq_base"
compile_driver "$TMP/wt-ref"  "$lib_ref_eq"  "$TMP/eq_ref"

gate_fail=0
# horizon sweep (ns steps nin nhid nout): short horizons discriminate best
for cfg in "1 1 8 256 8" "1 10 8 256 8" "1 50 8 256 8" "1 200 8 256 8" "4 50 6 128 6"; do
  echo "  cfg[$cfg]"
  "$TMP/eq_base" equiv $cfg "$TMP/A" >/dev/null
  "$TMP/eq_base" equiv $cfg "$TMP/B" >/dev/null   # same binary again -> noise floor
  "$TMP/eq_ref"  equiv $cfg "$TMP/C" >/dev/null
  if ! cmp_py "$TMP/A" "$TMP/B" "$TMP/C"; then gate_fail=1; fi
done
if [ "$gate_fail" -ne 0 ]; then
  echo "EQUIVALENCE GATE FAILED — refactor diverges beyond the engine's own noise."
  exit 1
fi
echo "EQUIVALENCE GATE PASSED (refactor stays within intrinsic FP-atomic nondeterminism)."

echo "== UNIT TESTS (refactor, incl. input-validation hardening) =="
cmake -S "$TMP/wt-ref" -B "$TMP/wt-ref/b_test" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCUNXON_CUDA_ARCH="$ARCH" -DCUNXON_BUILD_EXAMPLES=OFF \
      -DCUNXON_BUILD_SHARED=OFF -DCUNXON_BUILD_TESTS=ON >/dev/null 2>&1
cmake --build "$TMP/wt-ref/b_test" -j --target test_cunxon >/dev/null 2>&1
if ! "$TMP/wt-ref/b_test/test_cunxon"; then
  echo "UNIT TESTS FAILED"; exit 1
fi

echo "== BENCHMARK (Release = --use_fast_math, real perf config) =="
lib_base_be="$(build_lib "$TMP/wt-base" Release)"
lib_ref_be="$(build_lib  "$TMP/wt-ref"  Release)"
compile_driver "$TMP/wt-base" "$lib_base_be" "$TMP/be_base"
compile_driver "$TMP/wt-ref"  "$lib_ref_be"  "$TMP/be_ref"

# Shared Colab GPUs have high run-to-run variance, so take REPS interleaved
# measurements (base,ref alternating to cancel thermal/tenant drift) and report
# the MEDIAN with [min-max], plus a speedup from the medians. A single-shot
# number is not a defensible perf claim.
REPS="${REPS:-7}"
echo "reps=$REPS  steps/rep=$STEPS_BENCH  (median[min-max])"
printf "%-8s %-26s %-26s %-9s\n" "spheres" "base steps/s" "ref steps/s" "speedup"
for ns in $SPHERES_BENCH; do
  bvals=""; rvals=""
  for r in $(seq 1 "$REPS"); do
    b="$("$TMP/be_base" bench $ns $STEPS_BENCH 8 256 8 30 | grep -o '[0-9.]* steps/s' | grep -o '[0-9.]*')"
    rr="$("$TMP/be_ref" bench $ns $STEPS_BENCH 8 256 8 30 | grep -o '[0-9.]* steps/s' | grep -o '[0-9.]*')"
    bvals="$bvals $b"; rvals="$rvals $rr"
  done
  python3 - "$ns" "$bvals" "$rvals" <<'PY'
import sys, statistics as st
ns=sys.argv[1]
b=[float(x) for x in sys.argv[2].split()]; r=[float(x) for x in sys.argv[3].split()]
bm,rm=st.median(b),st.median(r)
print("%-8s %-26s %-26s %-9s" % (
    ns, f"{bm:.0f} [{min(b):.0f}-{max(b):.0f}]",
        f"{rm:.0f} [{min(r):.0f}-{max(r):.0f}]",
        f"{rm/bm:.2f}x" if bm>0 else "n/a"))
PY
done
echo "== done =="
git worktree remove -f "$TMP/wt-base" >/dev/null 2>&1 || true
git worktree remove -f "$TMP/wt-ref"  >/dev/null 2>&1 || true
