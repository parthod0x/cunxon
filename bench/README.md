# cuNxon bench — equivalence gate + perf benchmark

Validates the device-resident-stats refactor (and later step-pipeline changes)
two ways:

1. **State-equivalence gate** — upstream and refactored builds run the *same*
   deterministic multi-sphere network for N train steps on a fixed input stream,
   then hash the full observable state (per-sphere `U / h / s_tilde / s /
   firing_rate / astrocyte`, all readouts, and the energy accumulator). The two
   hashes **must be identical** — the refactor is behaviour-preserving, so any
   divergence is a port bug, not an improvement.

   The gate builds with `-DCMAKE_BUILD_TYPE=RelWithDebInfo`, which does **not**
   pass `--use_fast_math`, so device float division is IEEE `prec-div` and
   matches the upstream host-side division bit-for-bit. (In a `Release`
   `--use_fast_math` build, moving a division from host to device would produce
   tiny approximate-division ULP differences that are a fast-math artifact, not
   a behaviour change — so the gate deliberately avoids that build.)

2. **Benchmark** — both builds in `Release` (the real `--use_fast_math` config),
   timing M train steps across a sphere-count sweep. The refactor removes the
   per-step host barriers that serialized sphere streams, so the win grows with
   sphere count.

## Run (Colab T4 or any CUDA box)

```bash
# from the fork repo root (dir with CMakeLists.txt)
ARCH=75 ./bench/run_colab.sh          # T4 = sm_75; A100 = 80, L4/4090 = 89
```

Override knobs via env: `STEPS_EQUIV`, `STEPS_BENCH`, `SPHERES_BENCH="1 2 4 8 16"`.

The script creates git tags `baseline` (upstream import) and `refactor` (HEAD),
checks both out in parallel worktrees, builds each, runs the gate, and prints a
speedup table. A non-zero exit means the equivalence gate failed.

## Files
- `equiv_bench.cu` — the driver (modes: `equiv`, `bench`). Version-independent;
  uses only the public `cuNxon.h` API.
- `run_colab.sh` — builds both versions, runs gate + benchmark.
