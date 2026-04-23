/*
 * reduction.c — element-wise vector sum reduction across MPI ranks.
 *
 * Three implementations are compared:
 *   1. naive: every non-root rank sends its array to root; root sums sequentially.
 *            Communication cost:  O(p) messages to root, O(N * p) work at root.
 *   2. tree : binary-tree reduction in log2(p) rounds. Balanced work, latency O(log p).
 *   3. builtin: MPI_Reduce with MPI_SUM. Our correctness and performance baseline.
 *
 * Each rank holds a local array of N doubles initialised to rank + 1 so the
 * expected result on root is sum_{r=0..p-1} (r+1) = p*(p+1)/2 in every slot.
 * This gives a cheap correctness check.
 *
 * Output: CSV rows on stdout (rank 0 only):
 *   implementation,n_procs,array_size,iteration,time_sec
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define WARMUP_ITERS 2
#define TIMED_ITERS  5

/* ------------------------------------------------------------------ */
/* Implementation 1: naive — gather all arrays at root, sum there.     */
/* ------------------------------------------------------------------ */
static void reduce_naive(const double *local, double *result,
                         int n, int rank, int nprocs, MPI_Comm comm)
{
    if (rank == 0) {
        memcpy(result, local, n * sizeof(double));
        double *buf = (double *) malloc(n * sizeof(double));
        for (int src = 1; src < nprocs; ++src) {
            MPI_Recv(buf, n, MPI_DOUBLE, src, 0, comm, MPI_STATUS_IGNORE);
            for (int i = 0; i < n; ++i) result[i] += buf[i];
        }
        free(buf);
    } else {
        MPI_Send(local, n, MPI_DOUBLE, 0, 0, comm);
    }
}

/* ------------------------------------------------------------------ */
/* Implementation 2: tree — binary-tree reduction in log2(p) rounds.   */
/*                                                                     */
/* At round d (stride = 2^d), ranks that are multiples of 2*stride     */
/* receive from rank+stride and accumulate. Ranks that are multiples   */
/* of stride but not of 2*stride send, then drop out.                  */
/* ------------------------------------------------------------------ */
static void reduce_tree(const double *local, double *result,
                        int n, int rank, int nprocs, MPI_Comm comm)
{
    memcpy(result, local, n * sizeof(double));
    double *buf = (double *) malloc(n * sizeof(double));

    for (int stride = 1; stride < nprocs; stride *= 2) {
        int partner_group = stride * 2;
        if (rank % partner_group == 0) {
            int src = rank + stride;
            if (src < nprocs) {
                MPI_Recv(buf, n, MPI_DOUBLE, src, 0, comm, MPI_STATUS_IGNORE);
                for (int i = 0; i < n; ++i) result[i] += buf[i];
            }
        } else if (rank % partner_group == stride) {
            int dst = rank - stride;
            MPI_Send(result, n, MPI_DOUBLE, dst, 0, comm);
            break;  /* this rank has contributed; it's done. */
        }
    }
    free(buf);
}

/* ------------------------------------------------------------------ */
/* Implementation 3: MPI_Reduce baseline.                              */
/* ------------------------------------------------------------------ */
static void reduce_builtin(const double *local, double *result,
                           int n, int rank, int nprocs, MPI_Comm comm)
{
    (void) nprocs;  /* unused; MPI_Reduce knows the comm size */
    (void) rank;
    MPI_Reduce(local, result, n, MPI_DOUBLE, MPI_SUM, 0, comm);
}

/* ------------------------------------------------------------------ */
/* Correctness check on rank 0.                                        */
/* ------------------------------------------------------------------ */
static int verify(const double *result, int n, int nprocs)
{
    double expected = (double) nprocs * (nprocs + 1) / 2.0;
    for (int i = 0; i < n; ++i) {
        if (fabs(result[i] - expected) > 1e-6) {
            fprintf(stderr, "verify: mismatch at i=%d: got %f, want %f\n",
                    i, result[i], expected);
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Benchmark one implementation at one array size.                     */
/* ------------------------------------------------------------------ */
typedef void (*reduce_fn)(const double *, double *, int, int, int, MPI_Comm);

static void bench(const char *name, reduce_fn fn,
                  int n, int rank, int nprocs, MPI_Comm comm)
{
    double *local  = (double *) malloc(n * sizeof(double));
    /* Every rank needs a result buffer: the tree reduction uses it as its
     * own accumulation buffer before forwarding up the tree. Only rank 0's
     * final contents are meaningful. */
    double *result = (double *) malloc(n * sizeof(double));

    for (int i = 0; i < n; ++i) local[i] = (double)(rank + 1);

    /* warmup */
    for (int w = 0; w < WARMUP_ITERS; ++w) {
        MPI_Barrier(comm);
        fn(local, result, n, rank, nprocs, comm);
    }

    /* timed iterations */
    for (int it = 0; it < TIMED_ITERS; ++it) {
        MPI_Barrier(comm);
        double t0 = MPI_Wtime();
        fn(local, result, n, rank, nprocs, comm);
        double t1 = MPI_Wtime();

        if (rank == 0) {
            if (!verify(result, n, nprocs)) {
                fprintf(stderr, "%s failed correctness at n=%d\n", name, n);
                MPI_Abort(comm, 1);
            }
            printf("%s,%d,%d,%d,%.9f\n", name, nprocs, n, it, t1 - t0);
        }
    }

    free(local);
    free(result);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    /* Array sizes: 2^10 .. 2^22 doubles (1 KiB .. 32 MiB per rank). */
    const int sizes[] = {
        1 << 10, 1 << 12, 1 << 14, 1 << 16,
        1 << 18, 1 << 20, 1 << 22
    };
    const int nsizes = sizeof(sizes) / sizeof(sizes[0]);

    if (rank == 0) {
        printf("implementation,n_procs,array_size,iteration,time_sec\n");
        fflush(stdout);
    }

    for (int s = 0; s < nsizes; ++s) {
        bench("naive",   reduce_naive,   sizes[s], rank, nprocs, MPI_COMM_WORLD);
        bench("tree",    reduce_tree,    sizes[s], rank, nprocs, MPI_COMM_WORLD);
        bench("builtin", reduce_builtin, sizes[s], rank, nprocs, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}
