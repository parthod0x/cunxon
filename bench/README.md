# cuNxon bench — equivalence gate + perf benchmark

Validates the device-resident-stats refactor (and later step-pipeline changes)
two ways:

1. **Equivalence gate (noise-floor method)** — cuNxon is **not** bit-reproducible:
   its scatter kernels and the activity-stat reduction use floating-point
   `atomicAdd`, which is non-associative, so two runs of the *same* binary differ
   at the ULP level and amplify through the trinary thresholding. A byte-exact
   hash is therefore the wrong tool and gives false failures.

   Instead the gate measures the engine's intrinsic run-to-run **noise floor**
   (run `base` twice, take `max|ΔU|`) and checks that the refactor's divergence
   from base (`base` vs `ref`) is **no larger than that floor**, across a horizon
   sweep (1 → 200 steps). Equivalent ⇔ the refactor adds no divergence beyond the
   engine's own nondeterminism. Short horizons discriminate best (little
   amplification yet), so a real regression shows up as `base|ref` ≫ `base|base`
   at low step counts.

   Built with `-DCMAKE_BUILD_TYPE=RelWithDebInfo` (no `--use_fast_math`, so device
   division is IEEE `prec-div`); the numeric compare is in `run_colab.sh`.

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
