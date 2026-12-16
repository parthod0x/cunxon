#!/usr/bin/env bash
# =============================================================================
#  run_colab.sh  --  build upstream + refactored cuNxon side by side, run the
#  state-equivalence gate, then benchmark. Designed for a Colab T4 (sm_75) but
#  works on any CUDA box; override arch with  ARCH=86 ./run_colab.sh  etc.
#
#  Run it from the repo root of the cuNxon fork (the dir with CMakeLists.txt).
#  Requires git tags  baseline  (upstream import) and  refactor  (HEAD) to exist
#  (this script creates them from known commits if missing).
# =============================================================================
set -euo pipefail

ARCH="${ARCH:-75}"
STEPS_EQUIV="${STEPS_EQUIV:-200}"
STEPS_BENCH="${STEPS_BENCH:-400}"
SPHERES_BENCH="${SPHERES_BENCH:-1 2 4 8}"
ROOT="$(pwd)"
TMP="$(mktemp -d)"
cp bench/equiv_bench.cu "$TMP/eb.cu"

# tags (idempotent): baseline = the upstream-import commit, refactor = HEAD
git rev-parse -q --verify refactor >/dev/null 2>&1 || git tag refactor HEAD
if ! git rev-parse -q --verify baseline >/dev/null 2>&1; then
  base="$(git log --reverse --format=%H | head -1)"   # first commit = upstream import
  git tag baseline "$base"
fi

echo "== worktrees =="
rm -rf "$TMP/wt-base" "$TMP/wt-ref"
git worktree add -f "$TMP/wt-base" baseline >/dev/null
git worktree add -f "$TMP/wt-ref"  refactor >/dev/null

build_lib() {  # $1=srcdir  $2=buildtype  -> echoes static lib path
  local src="$1" bt="$2" bdir="$1/b_$2"
  cmake -S "$src" -B "$bdir" -DCMAKE_BUILD_TYPE="$bt" \
        -DCUNXON_CUDA_ARCH="$ARCH" -DCUNXON_BUILD_TESTS=OFF \
        -DCUNXON_BUILD_EXAMPLES=OFF -DCUNXON_BUILD_SHARED=OFF >/dev/null 2>&1
  cmake --build "$bdir" -j --target cunxon_static >/dev/null 2>&1
  echo "$bdir/libcunxon_static.a"
}

compile_driver() {  # $1=srcdir $2=libpath $3=out  (prec-div: no --use_fast_math)
  nvcc -std=c++14 -O2 -arch="sm_${ARCH}" -I"$1/include" \
       "$TMP/eb.cu" "$2" -lcurand -o "$3"
}

echo "== EQUIVALENCE GATE (RelWithDebInfo = prec-div, IEEE division) =="
lib_base_eq="$(build_lib "$TMP/wt-base" RelWithDebInfo)"
lib_ref_eq="$(build_lib  "$TMP/wt-ref"  RelWithDebInfo)"
compile_driver "$TMP/wt-base" "$lib_base_eq" "$TMP/eq_base"
compile_driver "$TMP/wt-ref"  "$lib_ref_eq"  "$TMP/eq_ref"

gate_fail=0
for cfg in "1 $STEPS_EQUIV 8 256 8" "2 $STEPS_EQUIV 8 192 8" "4 $STEPS_EQUIV 6 128 6"; do
  hb="$("$TMP/eq_base" equiv $cfg)"
  hr="$("$TMP/eq_ref"  equiv $cfg)"
  echo "  cfg[$cfg]"
  echo "    base: $hb"
  echo "    ref : $hr"
  # compare the state_hash token only
  tb="$(echo "$hb" | grep -o 'state_hash=[0-9a-f]*')"
  tr="$(echo "$hr" | grep -o 'state_hash=[0-9a-f]*')"
  if [ "$tb" = "$tr" ]; then echo "    => MATCH"; else echo "    => MISMATCH"; gate_fail=1; fi
done
if [ "$gate_fail" -ne 0 ]; then
  echo "EQUIVALENCE GATE FAILED — refactor is NOT behaviour-preserving. Stop."
  exit 1
fi
echo "EQUIVALENCE GATE PASSED."

echo "== BENCHMARK (Release = --use_fast_math, real perf config) =="
lib_base_be="$(build_lib "$TMP/wt-base" Release)"
lib_ref_be="$(build_lib  "$TMP/wt-ref"  Release)"
compile_driver "$TMP/wt-base" "$lib_base_be" "$TMP/be_base"
compile_driver "$TMP/wt-ref"  "$lib_ref_be"  "$TMP/be_ref"

printf "%-10s %-14s %-14s %-10s\n" "spheres" "base steps/s" "ref steps/s" "speedup"
for ns in $SPHERES_BENCH; do
  ob="$("$TMP/be_base" bench $ns $STEPS_BENCH 8 256 8 20)"
  orr="$("$TMP/be_ref"  bench $ns $STEPS_BENCH 8 256 8 20)"
  sb="$(echo "$ob"  | grep -o '[0-9.]* steps/s' | grep -o '[0-9.]*')"
  sr="$(echo "$orr" | grep -o '[0-9.]* steps/s' | grep -o '[0-9.]*')"
  sp="$(awk "BEGIN{ if ($sb>0) printf \"%.2fx\", $sr/$sb; else print \"n/a\" }")"
  printf "%-10s %-14s %-14s %-10s\n" "$ns" "$sb" "$sr" "$sp"
done

echo "== done =="
git worktree remove -f "$TMP/wt-base" >/dev/null 2>&1 || true
git worktree remove -f "$TMP/wt-ref"  >/dev/null 2>&1 || true
