# Grackle ML Surrogate — CPU performance notes (happiness cluster)

**Date:** 2026-07-08
**Cluster:** happiness (SNU)
**Repo/branch:** `HyeonyongKim/enzo-grackle`, branch `gsur-cpu-vectorized` (commit `56853b10`)
**Files involved:** `src/enzo/GrackleSurrogate.C`, `src/enzo/GrackleSurrogate.h`, `src/enzo/Grid_GrackleWrapper.C`

This documents why the surrogate run was slower than grackle, the fix applied,
and the limits that remain — so it can be reproduced / carried to other clusters.

---

## 1. Symptom

Two identical Enzo runs (same ICs, same `parameter_file.txt`, restart `RD0003`):

- `grackle_original/` — stock grackle chemistry
- `grackle_test/`     — ML surrogate (`GSUR_WEIGHTS` env set)

The surrogate run was **~10× slower per cycle** (`Evtime`, last column):
≈ 848 s/cycle vs ≈ 86 s/cycle originally.

---

## 2. Root cause — surrogate compiled without SIMD vectorization

The batched inference kernels (`gsur_block`, `gemm_b`, `rmsnorm_b`) were written to
auto-vectorize, but **only at `-O3`**. See the comment in `GrackleSurrogate.C`
(~line 55): at `-O2` the fixed-length inner loops stay scalar and run "~30–50×
slower".

Enzo builds **every** file at `-O2` with no `-march`:

- `CONFIG_OPT = high`  →  `MACH_OPT_HIGH = -O2` in `src/enzo/Make.mach.linux-gnu`
- Compiler is **gcc 8.5.0**, which does **not** auto-vectorize at `-O2`
  (that became default only in gcc 12), and with no `-march` targets only SSE2.

So the surrogate's matmuls ran fully scalar — leaving the node's AVX-512 idle.

---

## 3. Measurements

### Micro-benchmark (single core; per-cell cost of the MLP)

| Build flags                         | µs/cell | note |
|-------------------------------------|---------|------|
| `-O2` (the shipped default)         | **361** | scalar — the bug |
| `-O3`                               | 64.6    | 5.6× faster |
| `-O3 -march=native`                 | 57.7    | 6.3× faster |
| `-O3 -march=skylake-avx512` **512-bit** (`-mprefer-vector-width=512`) | 85 | **slower** — Skylake down-clocks under full AVX-512 |
| `-O3` + `target("avx2","fma")`      | 52.5    | portable, same speed |

Conclusion: **256-bit vectorization is optimal**; 512-bit is counter-productive
here (kernel width `GSUR_B=64`, d=128 is not wide enough to pay back the clock hit).

### In-run (`GRACKLE_TIMER` from `stderr`, ~1800 s wall window)

| Run       | chem time | % of wall | calls | cells      | µs/cell |
|-----------|-----------|-----------|-------|------------|---------|
| surrogate | 760.6 s   | **40.8%** | 77    | 14.96 M    | **50.82** |
| grackle   | 106.4 s   | 5.91%     | 1103  | 142.86 M   | **0.74** |

The measured **50.82 µs/cell** matches the benchmark prediction (~52) — the fix
landed exactly as expected.

---

## 4. The fix

A **per-file pragma** at the top of `GrackleSurrogate.C` (before the includes),
so a normal `-O2` `make` lifts **only this file** to `-O3` + SIMD without
touching the rest of Enzo (no risk to hydro results, no machine-file edits):

```c
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3","unroll-loops")
#pragma GCC target("avx512f","avx512bw","avx512dq","avx512vl","fma")
#endif
```

Result: **361 → 50.8 µs/cell (7.1×)**.

**Why a pragma and not `-march=native` in the Makefile:** the pragma's `target(...)`
is ISA-scoped, so a build on the **Ice Lake login node** stays safe on the
**Skylake compute nodes** (the pragma restricts codegen to the listed common
subset; `-march=native` would emit Ice-Lake-only ops that SIGILL on Skylake).

**Rejected alternative:** a Makefile line
`GrackleSurrogate.o: CXXFLAGS += -O3 -march=native -ffast-math -funroll-loops`
was present in the working tree and removed. `-march=native` is a SIGILL risk
(built on Ice Lake, run on Skylake) and `-ffast-math` changes float semantics
(the surrogate is float32 parity-tested against PyTorch). A checksum test showed
no output change from `-ffast-math` on sample inputs, but it is a latent
parity/robustness risk and is unnecessary — the pragma alone gives the full speedup.

---

## 5. The limit that remains — surrogate is still ~69× grackle

Even fully vectorized, **50.8 µs/cell is ~69× grackle's 0.74 µs/cell.** This is
fundamental, not an implementation issue:

- The network (d=128, L=4, h=384) does ≈ 0.59 M multiply-adds ≈ **1.19 MFLOP/cell**
  (4 layers × 3 matmuls of 384×128, plus embed + head).
- 1.19 MFLOP ÷ 50.8 µs = **~23 GFLOP/s**, ≈ **54% of a Skylake 6150 core's peak**
  — good utilization; the time is real compute, not waste.
- Grackle's 0.74 µs/cell is table lookups + a few sub-cycled vector ops — vastly
  fewer FLOPs. No compiler flag closes a 69× arithmetic gap.

**To actually beat grackle** the surrogate must get ~50–70× cheaper:
1. **Smaller network** (retrain: smaller d / L / h) — the main lever; open question
   is whether accuracy survives.
2. **GPU offload** — a batched MLP is near-free on a GPU. The `[unit][GSUR_B]`
   unit-major layout in `gsur_block` (fixed-length inner loops, no reductions) is
   already GPU-friendly.
3. OpenMP does **not** help this job: it already runs 72 MPI ranks on 72 physical
   cores (2 nodes × 36), so there are no spare cores to thread onto.
4. `GSUR_REFRESH` is an accuracy knob, not a speed one (it runs real grackle a
   fraction of the time → slower).

---

## 6. Hardware inventory (happiness)

| Host              | CPU                      | µarch        | AVX-512 (f/bw/dq/vl + fma) |
|-------------------|--------------------------|--------------|----------------------------|
| login (`happiness`) | Xeon Silver 4309Y      | Ice Lake     | yes (+ vbmi/ifma — superset) |
| node01            | Xeon Gold 6248R          | Cascade Lake | yes |
| node07, node10, node11 | Xeon Gold 6150      | Skylake-SP   | yes |

All compute nodes support the pragma's AVX-512 subset, so the current binary runs
on all of them. **Note:** the login node is a *superset* (Ice Lake) — this is
exactly why `-march=native` from the login node is unsafe for the Skylake nodes,
and why the ISA-scoped pragma is used instead.

Toolchain: gcc/g++ 8.5.0; MPI = mpich-4.1.2 (`/home/HY.Kim/install/mpich-4.1.2`).

---

## 7. Build & deploy (what was done)

```bash
cd /home/HY.Kim/install/enzo/enzo-sdev/src/enzo
rm -f GrackleSurrogate.o
make                                   # recompiles the file + relinks enzo.exe
cp -f enzo.exe /data2/HY.Kim/highz/agn/grackle_test/enzo.exe
```

Run driver (`grackle_test/mpi.sh`) sets the surrogate on via:
```
export GSUR_WEIGHTS=/home/HY.Kim/install/enzo/enzo-sdev/uvbheal_d128/weights.bin
```
Weights header reports: `d=128 L=4 h=384, MLP+QSS`.
Surrogate active only when `MultiSpecies == 2` (see `Grid_GrackleWrapper.C`).

---

## 8. Porting to another cluster (e.g. the GPU cluster's CPU)

- **Only take `src/enzo/GrackleSurrogate.C`** from branch `gsur-cpu-vectorized`.
  Do **not** take `Make.mach.linux-gnu` — it has happiness-specific install paths.
  ```bash
  git fetch origin
  git checkout origin/gsur-cpu-vectorized -- src/enzo/GrackleSurrogate.C
  ```
- **If that cluster's CPU lacks AVX-512**, change the pragma target to the portable
  form (verified same speed):
  ```c
  #pragma GCC target("avx2","fma")
  ```
  Otherwise the build crashes with an illegal instruction when the surrogate runs.
  If it lacks AVX2 too, use `#pragma GCC optimize("O3")` alone (still ~5× over `-O2`).
