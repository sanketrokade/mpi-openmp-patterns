# Benchmarking methodology

Notes on how every pattern in this repo is measured, and what the numbers
should and should not be read as.

## What we measure

For each pattern we report **wall-clock time of one invocation of the
operation**, excluding setup, allocation, and correctness checks. Timing
is taken with `MPI_Wtime()` on rank 0 and bracketed by an `MPI_Barrier`
on entry, so we measure the time from "everyone ready" to "root has the
answer".

## How we run

- **2 warmup iterations** before any timed measurement. MPI implementations
  lazily initialise collective algorithms; the first call of a given
  collective is often 10–100× slower than steady state.
- **5 timed iterations** per (implementation × input size). We emit one CSV
  row per iteration rather than a single mean, so the reader can see the
  spread themselves and compute their preferred statistic (we default to
  median in the plots — robust to one-off stalls).
- **Correctness is verified every iteration.** If a run produces a wrong
  answer, the benchmark aborts. Fast-but-wrong is not a win.

## What the numbers mean

These are **microbenchmarks on a quiet cluster**. Treat them as:

- ✅ a comparison of algorithms at the same problem size on the same
  hardware
- ✅ evidence of the expected asymptotic shape (e.g. `O(log p)` latency
  for tree reductions)
- ❌ not an absolute performance target
- ❌ not directly comparable across machines without normalisation

## Reporting format

All benchmarks emit CSV with the columns:

```
implementation, n_procs, array_size, iteration, time_sec
```

This is stable across every pattern in the repo — one `plot_results.py`
works for all of them.

## Noise sources we don't remove

On a shared or virtualised cluster (like the Virtual HPC Cluster this was
originally written against), the following show up in the tail and we
don't filter them:

- OS scheduling jitter and context switches.
- Page-fault cost on the first access to a freshly `malloc`'d buffer
  (the warmup helps but doesn't fully hide it for the largest sizes).
- NIC contention with other jobs, on a real shared system.

Reporting median-of-5 handles most of this; a deeper study would want
median-of-21 and explicit tail-percentile reporting.
