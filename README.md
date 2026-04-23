# MPI + OpenMP Pattern Library

A curated collection of canonical parallel programming patterns implemented in C
with MPI and OpenMP. Each pattern is self-contained, benchmarked, and documented
with a short theory note plus measured speedup / efficiency curves.

Built and tested on a 3-node Virtual HPC Cluster. Intended as:

- A reference for HPC practitioners who want clean, minimal implementations.
- Study material for CDAC Scientist B (HPC Systems & Software Development).
- A working example of how to benchmark parallel code honestly.

## Patterns

| # | Pattern | Model | Status |
|---|---------|-------|--------|
| 01 | Reduction (sum) | MPI | ✅ done |
| 02 | Parallel for (SAXPY) | OpenMP | ✅ done |
| 03 | Prefix scan | MPI | ⏳ planned |
| 04 | Broadcast (tree vs linear) | MPI | ⏳ planned |
| 05 | Scatter / Gather | MPI | ⏳ planned |
| 06 | Producer–consumer | OpenMP | ⏳ planned |
| 07 | Pipeline | MPI | ⏳ planned |
| 08 | Nested parallelism | MPI + OpenMP | ⏳ planned |
| 09 | Stencil (1D heat) | MPI + OpenMP | ⏳ planned |
| 10 | All-reduce (ring) | MPI | ⏳ planned |

## Repository layout

```
mpi-openmp-patterns/
├── patterns/           # one directory per pattern
│   ├── 01-mpi-reduction/
│   │   ├── README.md       # theory note + results
│   │   ├── reduction.c     # the implementation(s)
│   │   ├── Makefile
│   │   └── run_benchmark.sh
│   └── 02-openmp-saxpy/
│       ├── README.md
│       ├── saxpy.c
│       ├── Makefile
│       └── run_benchmark.sh
├── scripts/
│   ├── plot_results.py     # plots for pattern 01
│   └── plot_saxpy.py       # plots for pattern 02
├── results/            # generated CSVs and PNG plots
└── docs/
    ├── benchmarking.md     # how we measure, why, and what to trust
    └── examples/           # sample CSVs + plots from real runs
```

## Requirements

- An MPI implementation (OpenMPI or MPICH). Tested with OpenMPI 4.x.
- A C compiler (`gcc` ≥ 9).
- Python 3.9+ with `pandas` and `matplotlib` for plots.

## Quick start

```bash
# build everything
make

# Pattern 01: MPI reduction on 4 processes
cd patterns/01-mpi-reduction
./run_benchmark.sh 4
python3 ../../scripts/plot_results.py results.csv

# Pattern 02: OpenMP SAXPY thread scaling
cd ../02-openmp-saxpy
./run_benchmark.sh
python3 ../../scripts/plot_saxpy.py results.csv
```

## License

MIT. See `LICENSE`.

## Author

Sanket Rokade — [GitHub](https://github.com/sanketrokade) · [LinkedIn](https://www.linkedin.com/in/sanket-rokade-00a85a22a)
