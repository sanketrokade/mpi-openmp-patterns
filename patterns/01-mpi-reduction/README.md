# 01 — MPI Reduction

Element-wise sum reduction of vectors across MPI ranks. Each rank `r` holds a
local vector `v_r` of length `N`. The output on rank 0 is
`sum_{r=0..p-1} v_r`.

This directory compares three implementations so the communication cost of
each is visible side-by-side.

## Implementations

### 1. `naive` — gather at root

Every non-root rank sends its full vector to rank 0. Rank 0 receives them one
at a time and accumulates into its local buffer.

```
  rank 0  <── v1 ── rank 1
  rank 0  <── v2 ── rank 2
  rank 0  <── v3 ── rank 3
  ...
```

- **Messages:** `p − 1` to root.
- **Work at root:** `(p − 1) * N` additions, done sequentially.
- **Latency:** linear in `p`. All other ranks sit idle after sending.

This is the implementation people accidentally write on day one. It's useful
here as a baseline to show *why* you don't want it.

### 2. `tree` — manual binary tree

Balanced `log2(p)` rounds. At round `d` (stride `2^d`) the ranks pair up
`(k, k + stride)`; the lower rank accumulates, the upper rank sends and drops
out.

```
  round 0:  0<-1  2<-3  4<-5  6<-7
  round 1:  0<-2        4<-6
  round 2:  0<-4
```

- **Messages:** `p − 1` total, but spread across `log2(p)` rounds.
- **Work per rank:** at most `log2(p) * N` additions.
- **Latency:** `O(log p)` rounds of communication.

Only exactly correct for power-of-two `p`; for non-power-of-two it still
terminates with the correct result because out-of-range partners are skipped,
but the tree is unbalanced.

### 3. `builtin` — `MPI_Reduce`

The MPI implementation picks its own algorithm (usually a recursive-halving
or binomial tree, sometimes a pipelined variant for large messages). This is
the honest baseline — if our hand-written tree comes close, we're doing well.

## Running

```bash
make
./run_benchmark.sh 4              # 4 processes
python3 ../../scripts/plot_results.py results.csv
```

The benchmark sweeps array sizes from 2^10 doubles (8 KiB per rank) to
2^22 doubles (32 MiB per rank), runs 2 warmup iterations and 5 timed
iterations per (implementation × size), and writes one CSV row per timed
iteration.

## Expected results

See `docs/examples/` in the repo root for a sample CSV and plots produced
by this benchmark on 4 ranks.

A few predictions before you run (generate your own plots and see if they
hold):

- **Small `N` (< ~1 KiB):** all three implementations are latency-bound.
  `naive` loses because its latency scales with `p`; `tree` and `builtin`
  are comparable.
- **Large `N` (> ~1 MiB):** `naive` catastrophically loses — the root does
  all the addition work sequentially. `tree` stays competitive with
  `builtin` for power-of-two `p`.
- **`builtin` vs `tree`:** expect `builtin` to edge ahead at very large
  messages (OpenMPI and MPICH both switch to pipelined algorithms above a
  threshold), and to be more robust at non-power-of-two `p`.

## What this teaches

- Why collective operations exist as library primitives at all.
- How to read a reduction cost as `α · log p + β · N` (latency + bandwidth).
- How to instrument MPI code cleanly (`MPI_Barrier` before timing,
  `MPI_Wtime`, median over repeats, verify correctness every iteration).
