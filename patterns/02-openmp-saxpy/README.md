# 02 — OpenMP SAXPY

The canonical embarrassingly-parallel loop:

```
y[i] = a * x[i] + y[i]   for i = 0..N-1
```

Every iteration is independent — no data dependency, no synchronisation
needed. It should parallelise perfectly. In practice it's a lesson in
**memory bandwidth**: once a few threads are saturating the memory bus,
adding more threads stops helping.

## Implementations

### 1. `serial` — single-threaded baseline

Plain C loop, no pragmas. Used as the reference for computing speedup.

### 2. `parallel_for` — idiomatic OpenMP

```c
#pragma omp parallel for
for (int i = 0; i < n; ++i) {
    y[i] = a * x[i] + y[i];
}
```

Default `static` schedule gives each thread a contiguous chunk of the
iteration space. Good for uniform work like SAXPY. No `reduction` clause
is needed — every thread writes to disjoint memory.

### 3. `parallel_for_simd` — threads × vectors

```c
#pragma omp parallel for simd
for (int i = 0; i < n; ++i) {
    y[i] = a * x[i] + y[i];
}
```

Asks the compiler to emit SIMD instructions inside each thread's chunk.
With `-march=native -O2` modern compilers (GCC, Clang) will usually
auto-vectorise SAXPY anyway, so the explicit `simd` pragma may or may
not win — that's the point of benchmarking it.

## Running

```bash
make                              # needs gcc with OpenMP support
./run_benchmark.sh                # sweeps threads × sizes, writes results.csv
python3 ../../scripts/plot_saxpy.py results.csv
```

The binary internally sweeps:

- Array sizes: 2^16 (0.5 MiB), 2^20 (8 MiB), 2^24 (128 MiB)
- Thread counts: 1, 2, 4, 8

So one invocation produces the entire dataset. Adjust the `sizes[]` and
`threads[]` arrays at the bottom of `saxpy.c` to match your hardware —
e.g. include 16 / 32 threads on a fat node.

## What the plots show

`plot_saxpy.py` produces three figures:

1. **`speedup_vs_threads.png`** — one panel per array size. Shows
   measured speedup against the ideal linear line. The gap tells you
   how memory-bound the kernel is at that size.
2. **`efficiency_vs_threads.png`** — parallel efficiency (`speedup / threads`)
   for `parallel_for_simd`. Drops as thread count grows; the shape of
   the drop depends on array size.
3. **`time_vs_size.png`** — raw timing at max thread count vs. serial,
   log-log axes. Makes the bandwidth plateau visible at large N.

## Predictions

Before you run, reason about what you expect:

- **Small N (≤ cache):** data fits in L2/L3. Parallelism overhead
  dominates; 8 threads can be *slower* than serial.
- **Medium N:** data spills to main memory. This is where parallel_for
  shows its best speedup — probably 3–6× on a 4-core node.
- **Large N:** bandwidth-bound. Speedup plateaus well below thread
  count. Efficiency drops sharply.
- **SIMD bonus:** small and inconsistent — auto-vectorisation already
  catches most of it. On AVX-512 hardware it can matter more.

The *interesting* finding usually isn't "parallel is faster" — it's
*where* the speedup curve bends and why.

## What this teaches

- How to parallelise with a single pragma.
- Why speedup doesn't track thread count on memory-bound kernels.
- How to read a parallel efficiency plot.
- Why SAXPY is the standard microbenchmark for memory bandwidth
  (e.g. the STREAM benchmark uses the same kernel, renamed to "TRIAD").
