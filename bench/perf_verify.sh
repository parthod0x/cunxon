#!/usr/bin/env bash
# =============================================================================
#  perf_verify.sh  --  rigorous INTERLEAVED perf comparison: baseline vs HEAD.
#
#  Why: Colab/T4 is shared-tenant, so throughput drifts over tens of seconds.
#  A base-pass-then-ref-pass benchmark lets that drift masquerade as (or hide)
#  a real speedup. This harness instead measures base and ref ADJACENT in time,
#  many reps, and reports the median of the PAIRED per-rep ratio ref/base --
#  slow drift cancels within each pair -- plus a sign-test win-rate. That paired
#  ratio is the trustworthy number; the separate medians are shown for context.
#
#  Run from the fork repo root:   ARCH=75 REPS=21 bash bench/perf_verify.sh
# =============================================================================
set -euo pipefail

ARCH="${ARCH:-75}"
REPS="${REPS:-21}"
STEPS="${STEPS:-800}"
WARMUP="${WARMUP:-30}"
CONFIGS=("${CONFIGS[@]:-}")
[ -z "${CONFIGS[0]:-}" ] && CONFIGS=("1 8 256 8" "2 8 256 8" "4 6 128 6" "8 6 128 6")
TMP="$(mktemp -d)"
cp bench/equiv_bench.cu "$TMP/eb.cu"

git rev-parse -q --verify refactor  >/dev/null 2>&1 || git tag -f refactor HEAD >/dev/null
git rev-parse -q --verify baseline >/dev/null 2>&1 || \
    git tag baseline "$(git log --reverse --format=%H | head -1)" >/dev/null

echo "== build worktrees (baseline vs HEAD), Release + fast-math =="
rm -rf "$TMP/wt-base" "$TMP/wt-ref"
git worktree add -f "$TMP/wt-base" baseline >/dev/null
git worktree add -f "$TMP/wt-ref"  refactor >/dev/null

build_lib() {  # $1=srcdir -> echoes lib path
  local bdir="$1/b_rel"
  cmake -S "$1" -B "$bdir" -DCMAKE_BUILD_TYPE=Release \
        -DCUNXON_CUDA_ARCH="$ARCH" -DCUNXON_BUILD_TESTS=OFF \
        -DCUNXON_BUILD_EXAMPLES=OFF -DCUNXON_BUILD_SHARED=OFF >/dev/null 2>&1
  cmake --build "$bdir" -j --target cunxon_static >/dev/null 2>&1
  echo "$bdir/libcunxon_static.a"
}
compile_driver() { nvcc -std=c++14 -O3 --use_fast_math -arch="sm_${ARCH}" \
                        -I"$1/include" "$TMP/eb.cu" "$2" -lcurand -o "$3" >/dev/null 2>&1; }

LB="$(build_lib "$TMP/wt-base")"; compile_driver "$TMP/wt-base" "$LB" "$TMP/bench_base"
LR="$(build_lib "$TMP/wt-ref")";  compile_driver "$TMP/wt-ref"  "$LR" "$TMP/bench_ref"

steps_per_s() {  # $1=binary  rest=cfg(nsph nin nhid nout) -> prints steps/s
  local b="$1"; shift; local nsph="$1" nin="$2" nhid="$3" nout="$4"
  "$b" bench "$nsph" "$STEPS" "$nin" "$nhid" "$nout" "$WARMUP" \
      | sed -n 's/.* \([0-9.]*\) steps\/s/\1/p'
}

echo "== INTERLEAVED paired timing: reps=$REPS, steps/rep=$STEPS, warmup=$WARMUP =="
printf "%-14s %12s %12s %10s %9s\n" "cfg(sph/n/h/o)" "base med/s" "ref med/s" "ratio*" "ref-wins"
for cfg in "${CONFIGS[@]}"; do
  read -r nsph nin nhid nout <<<"$cfg"
  bvals=(); rvals=(); ratios=()
  for ((r=0;r<REPS;++r)); do
    # adjacent base,ref each rep so drift cancels in the per-rep ratio
    b="$(steps_per_s "$TMP/bench_base" "$nsph" "$nin" "$nhid" "$nout")"
    rf="$(steps_per_s "$TMP/bench_ref"  "$nsph" "$nin" "$nhid" "$nout")"
    bvals+=("$b"); rvals+=("$rf"); ratios+=("$(awk -v a="$rf" -v b="$b" 'BEGIN{printf "%.5f", (b>0?a/b:0)}')")
  done
  python3 - "$nsph/$nin/$nhid/$nout" "${bvals[*]}" "${rvals[*]}" "${ratios[*]}" <<'PY'
import sys, statistics as st
tag=sys.argv[1]; b=[float(x) for x in sys.argv[2].split()]
r=[float(x) for x in sys.argv[3].split()]; ra=[float(x) for x in sys.argv[4].split()]
wins=sum(1 for x,y in zip(r,b) if x>y)
print(f"{tag:<14} {st.median(b):12.1f} {st.median(r):12.1f} {st.median(ra):9.3f}x {wins:>3}/{len(ra)}")
PY
done
echo "   *ratio = median of PER-REP ref/base (drift-cancelling, paired). >1 => ref faster."
echo "   A real speedup shows ratio>1 AND ref-wins near reps/reps. Overlap/~1.0 => no effect."
git worktree remove -f "$TMP/wt-base" >/dev/null 2>&1 || true
git worktree remove -f "$TMP/wt-ref"  >/dev/null 2>&1 || true
rm -rf "$TMP"
echo "== done =="
