/*
 * saxpy.c — SAXPY (y = a*x + y) parallelised three ways with OpenMP.
 *
 * SAXPY is the canonical "embarrassingly parallel" loop: every iteration
 * is independent, so it should parallelise trivially. In practice it also
 * turns into a useful teaching example because it's memory-bandwidth
 * bound — beyond a few threads you stop getting speedup, because the
 * memory subsystem, not the CPU, is the bottleneck.
 *
 * Three implementations:
 *   1. serial            — no OpenMP. The baseline for computing speedup.
 *   2. parallel_for      — one `#pragma omp parallel for`. Idiomatic OpenMP.
 *   3. parallel_for_simd — parallel + SIMD. Thread-level × vector-level.
 *
 * Output: CSV rows on stdout:
 *   implementation,n_threads,array_size,iteration,time_sec
 *
 * Build:  make
 * Run:    ./run_benchmark.sh
 */

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define WARMUP_ITERS 2
#define TIMED_ITERS  5

/* ------------------------------------------------------------------ */
/* Implementation 1: serial — baseline.                                */
/* ------------------------------------------------------------------ */
static void saxpy_serial(int n, double a, const double *x, double *y)
{
    for (int i = 0; i < n; ++i) {
        y[i] = a * x[i] + y[i];
    }
}

/* ------------------------------------------------------------------ */
/* Implementation 2: parallel_for — idiomatic OpenMP.                  */
/*                                                                     */
/* The default `static` schedule divides the iteration space into      */
/* contiguous chunks, one per thread. Perfect for uniform work like    */
/* SAXPY — every thread gets the same amount to do.                    */
/* ------------------------------------------------------------------ */
static void saxpy_parallel_for(int n, double a, const double *x, double *y)
{
    #pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        y[i] = a * x[i] + y[i];
    }
}

/* ------------------------------------------------------------------ */
/* Implementation 3: parallel_for + simd.                              */
/*                                                                     */
/* `simd` asks the compiler to vectorise each thread's inner loop      */
/* using SIMD instructions (SSE/AVX on x86, NEON on ARM). Gains on top */
/* of thread parallelism depend heavily on compiler flags (-march) and */
/* whether the compiler would have auto-vectorised anyway.             */
/* ------------------------------------------------------------------ */
static void saxpy_parallel_for_simd(int n, double a, const double *x, double *y)
{
    #pragma omp parallel for simd
    for (int i = 0; i < n; ++i) {
        y[i] = a * x[i] + y[i];
    }
}

/* ------------------------------------------------------------------ */
/* Correctness check.                                                  */
/* Initial state: x[i] = 1.0, y[i] = 2.0, a = 3.0.                     */
/* After one SAXPY: y[i] should be 3.0 * 1.0 + 2.0 = 5.0.              */
/* ------------------------------------------------------------------ */
static int verify(const double *y, int n)
{
    for (int i = 0; i < n; ++i) {
        if (fabs(y[i] - 5.0) > 1e-9) {
            fprintf(stderr, "verify: mismatch at i=%d: got %f, want 5.0\n",
                    i, y[i]);
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Benchmark one (implementation × threads × size) configuration.      */
/* ------------------------------------------------------------------ */
typedef void (*saxpy_fn)(int, double, const double *, double *);

static void bench(const char *name, saxpy_fn fn,
                  int n, int n_threads)
{
    omp_set_num_threads(n_threads);

    /* 64-byte alignment lets SIMD loads avoid extra work on AVX-512. */
    double *x = (double *) aligned_alloc(64, n * sizeof(double));
    double *y = (double *) aligned_alloc(64, n * sizeof(double));
    if (!x || !y) {
        fprintf(stderr, "alloc failed at n=%d\n", n);
        exit(1);
    }

    /* Warmup */
    for (int w = 0; w < WARMUP_ITERS; ++w) {
        for (int i = 0; i < n; ++i) { x[i] = 1.0; y[i] = 2.0; }
        fn(n, 3.0, x, y);
    }

    /* Timed iterations */
    for (int it = 0; it < TIMED_ITERS; ++it) {
        for (int i = 0; i < n; ++i) { x[i] = 1.0; y[i] = 2.0; }

        double t0 = omp_get_wtime();
        fn(n, 3.0, x, y);
        double t1 = omp_get_wtime();

        if (!verify(y, n)) {
            fprintf(stderr, "%s failed correctness at n=%d, threads=%d\n",
                    name, n, n_threads);
            exit(1);
        }

        printf("%s,%d,%d,%d,%.9f\n", name, n_threads, n, it, t1 - t0);
    }

    free(x);
    free(y);
}

int main(void)
{
    /* Array sizes: 2^16 (512 KiB), 2^20 (8 MiB), 2^24 (128 MiB per array). */
    const int sizes[] = { 1 << 16, 1 << 20, 1 << 24 };
    const int nsizes = sizeof(sizes) / sizeof(sizes[0]);

    /* Thread counts to sweep. */
    const int threads[] = { 1, 2, 4, 8 };
    const int nthreads = sizeof(threads) / sizeof(threads[0]);

    printf("implementation,n_threads,array_size,iteration,time_sec\n");
    fflush(stdout);

    for (int s = 0; s < nsizes; ++s) {
        for (int t = 0; t < nthreads; ++t) {
            int T = threads[t];

            /* serial only needs to be benched at T=1 — it ignores threads. */
            if (T == 1) {
                bench("serial", saxpy_serial, sizes[s], 1);
            }
            bench("parallel_for",      saxpy_parallel_for,      sizes[s], T);
            bench("parallel_for_simd", saxpy_parallel_for_simd, sizes[s], T);
        }
    }

    return 0;
}
