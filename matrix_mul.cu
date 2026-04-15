/*
 * matrix_mul.cu
 * CS 3000 — Group Project: GPU Matrix Multiplication
 *
 * Team:
 *   Ashton Gilmore  — Data Ingest & Distribute to CUDA
 *   Ben Thompson    — TUI | Data Display
 *   Jason Monsen    — CUDA Output to TUI
 *
 * Hardware target: NVIDIA RTX 4060 (Ada Lovelace, sm_89)
 * Build:  nvcc -arch=sm_89 -O2 --use_fast_math -o matrix_mul matrix_mul.cu
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#define TILE_SIZE  16
#define MAX_SHOW    8

#define CUDA_CHK(call)                                                  \
    do {                                                                \
        cudaError_t _e = (call);                                        \
        if (_e != cudaSuccess) {                                        \
            fprintf(stderr, "\n[CUDA ERROR] %s\n  -> %s:%d\n\n",       \
                cudaGetErrorString(_e), __FILE__, __LINE__);            \
            exit(EXIT_FAILURE);                                         \
        }                                                               \
    } while (0)


__global__ void kNaive(const float * __restrict__ A,
                       const float * __restrict__ B,
                       float *C,
                       int M, int N, int K)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++)
            acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

//Tiling from Nvidiai guide
__global__ void kTiled(const float * __restrict__ A,
                       const float * __restrict__ B,
                       float *C,
                       int M, int N, int K)
{
    __shared__ float sA[TILE_SIZE][TILE_SIZE];
    __shared__ float sB[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float acc = 0.0f;

    int numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    for (int t = 0; t < numTiles; t++) {
        int aCol = t * TILE_SIZE + threadIdx.x;
        int bRow = t * TILE_SIZE + threadIdx.y;

        sA[threadIdx.y][threadIdx.x] = (row < M && aCol < K)
            ? A[row * K + aCol] : 0.0f;
        sB[threadIdx.y][threadIdx.x] = (bRow < K && col < N)
            ? B[bRow * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int i = 0; i < TILE_SIZE; i++)
            acc += sA[threadIdx.y][i] * sB[i][threadIdx.x];

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = acc;
}


static void cpuMatMul(const float *A, const float *B, float *C,
                      int M, int N, int K)
{
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++)
                s += A[i * K + k] * B[k * N + j];
            C[i * N + j] = s;
        }
}

// checks
static float maxAbsError(const float *ref, const float *res, int n)
{
    float e = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(ref[i] - res[i]);
        if (d > e) e = d;
    }
    return e;
}

static float elapsedMs(cudaEvent_t start, cudaEvent_t stop)
{
    float ms = 0.0f;
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}

// title
static void tui_header(void)
{
    printf("\033[2J\033[H");
    printf("GPU Matrix Multiplication\n"
           "CS 3000 - Group Project\n"
           "Ashton Gilmore · Ben Thompson · Jason Monsen\n\n");
}

static void tui_section(const char *title)
{
    printf("\n-- %s ", title);
    int pad = 52 - (int)strlen(title);
    for (int i = 0; i < pad; i++) putchar('-');
    printf("\n");
}

static void tui_printMatrix(const float *M, int rows, int cols, const char *name)
{
    printf("  %s [%d x %d]:\n", name, rows, cols);

    int rShow = (rows > MAX_SHOW) ? 4 : rows;
    int cShow = (cols > MAX_SHOW) ? 4 : cols;

    if (rows > MAX_SHOW || cols > MAX_SHOW)
        printf("  (showing %d x %d corner)\n", rShow, cShow);

    for (int i = 0; i < rShow; i++) {
        printf("  | ");
        for (int j = 0; j < cShow; j++)
            printf("%8.3f ", M[i * cols + j]);
        if (cols > MAX_SHOW) printf("...");
        printf("|\n");
    }
    if (rows > MAX_SHOW)
        printf("  | ...\n");
}

static void flushStdin(void)
{
    int c;
    while ((c = getchar()) != '\n' && c != EOF);
}

static void waitEnter(void)
{
    printf("\n  Press Enter to continue...");
    fflush(stdout);
    flushStdin();
}

// Data Ingest
static float *ingestMatrix(int rows, int cols, const char *name)
{
    float *m = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!m) { fprintf(stderr, "malloc failed\n"); exit(1); }

    printf("  Enter %d x %d values for %s (row by row):\n", rows, cols, name);
    for (int i = 0; i < rows; i++) {
        printf("    Row %d: ", i);
        fflush(stdout);
        for (int j = 0; j < cols; j++) {
            if (scanf("%f", &m[i * cols + j]) != 1)
                m[i * cols + j] = 0.0f;
        }
    }
    printf("  Matrix ingested.\n");
    return m;
}

// run on GPU
typedef struct {
    int   M, N, K;
    float naiveMs, tiledMs, maxErr;
    int   verified;
} Result;

static Result runOnGPU(const float *hA, const float *hB, float *hC,
                       int M, int N, int K)
{
    Result res;
    memset(&res, 0, sizeof(res));
    res.M = M; res.N = N; res.K = K;
    res.maxErr = -1.0f;

    size_t szA = (size_t)M * K * sizeof(float);
    size_t szB = (size_t)K * N * sizeof(float);
    size_t szC = (size_t)M * N * sizeof(float);

    float *dA, *dB, *dC;
    CUDA_CHK(cudaMalloc(&dA, szA));
    CUDA_CHK(cudaMalloc(&dB, szB));
    CUDA_CHK(cudaMalloc(&dC, szC));

    CUDA_CHK(cudaMemcpy(dA, hA, szA, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(dB, hB, szB, cudaMemcpyHostToDevice));

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE,
              (M + TILE_SIZE - 1) / TILE_SIZE);

    cudaEvent_t t0, t1;
    CUDA_CHK(cudaEventCreate(&t0));
    CUDA_CHK(cudaEventCreate(&t1));

    /* warm-up */
    kTiled<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHK(cudaDeviceSynchronize());

    /* time naive */
    CUDA_CHK(cudaEventRecord(t0));
    kNaive<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHK(cudaEventRecord(t1));
    res.naiveMs = elapsedMs(t0, t1);

    /* time tiled */
    CUDA_CHK(cudaEventRecord(t0));
    kTiled<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHK(cudaEventRecord(t1));
    res.tiledMs = elapsedMs(t0, t1);

    CUDA_CHK(cudaMemcpy(hC, dC, szC, cudaMemcpyDeviceToHost));

    /* CPU verification (skip for very large matrices) */
    if ((long long)M * N * K < 50000000LL) {
        float *ref = (float *)malloc(szC);
        if (ref) {
            cpuMatMul(hA, hB, ref, M, N, K);
            res.maxErr  = maxAbsError(ref, hC, M * N);
            res.verified = 1;
            free(ref);
        }
    }

    CUDA_CHK(cudaEventDestroy(t0));
    CUDA_CHK(cudaEventDestroy(t1));
    CUDA_CHK(cudaFree(dA));
    CUDA_CHK(cudaFree(dB));
    CUDA_CHK(cudaFree(dC));

    return res;
}

// Output TUI
static void displayResult(const Result *r, const float *hC)
{
    tui_section("Results");

    printf("  A[%d x %d] * B[%d x %d] = C[%d x %d]\n\n",
           r->M, r->K, r->K, r->N, r->M, r->N);

    printf("  %-22s %9.4f ms\n", "Naive kernel:", r->naiveMs);
    printf("  %-22s %9.4f ms\n", "Tiled kernel:", r->tiledMs);

    if (r->tiledMs > 0.0f && r->naiveMs > 0.0f)
        printf("  %-22s %.2fx\n", "Tiled speedup:", r->naiveMs / r->tiledMs);

    double gflops = 2.0 * r->M * (double)r->N * r->K / (r->tiledMs * 1e6);
    printf("  %-22s %.2f GFLOPS\n", "Performance:", gflops);

    if (r->verified)
        printf("  Verification:          %s (max |err| = %.2e)\n",
               r->maxErr < 1e-2f ? "PASS" : "FAIL", r->maxErr);
    else
        printf("  Verification:          skipped (matrix too large)\n");

    if (r->M <= MAX_SHOW && r->N <= MAX_SHOW) {
        printf("\n");
        tui_printMatrix(hC, r->M, r->N, "C (result)");
    }
}

// Benchmarking
static void runBenchmark(void)
{
    tui_section("Benchmark -- Square Matrices (A[N x N] * B[N x N])");
    printf("  %-8s  %-14s  %-14s  %-10s  %-12s\n",
           "N", "Naive (ms)", "Tiled (ms)", "Speedup", "GFLOPS");
    printf("  %-8s  %-14s  %-14s  %-10s  %-12s\n",
           "--------", "--------------", "--------------",
           "----------", "------------");

    int sizes[] = {64, 128, 256, 512, 1024, 2048, 4096, 0};
    for (int i = 0; sizes[i]; i++) {
        int sz = sizes[i];
        size_t bytes = (size_t)sz * sz * sizeof(float);
        float *A = (float *)malloc(bytes);
        float *B = (float *)malloc(bytes);
        float *C = (float *)malloc(bytes);
        if (!A || !B || !C) {
            printf("  ! Out of host memory -- stopping benchmark.\n");
            free(A); free(B); free(C);
            break;
        }
        for (int j = 0; j < sz * sz; j++) {
            A[j] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
            B[j] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
        }

        Result r = runOnGPU(A, B, C, sz, sz, sz);

        double su = (r.naiveMs > 0.0f) ? r.naiveMs / r.tiledMs : 0.0;
        double gf = 2.0 * sz * (double)sz * sz / (r.tiledMs * 1e6);

        printf("  %-8d  %-14.4f  %-14.4f  %-10.2f  %-12.2f\n",
               sz, r.naiveMs, r.tiledMs, su, gf);
        fflush(stdout);

        free(A); free(B); free(C);
    }
    printf("\n  Benchmark complete.\n");
}

/* ================================================================
 * Main
 * ================================================================ */
int main(void)
{
    srand((unsigned int)time(NULL));

    tui_header();

    int running = 1;
    while (running) {
        tui_section("Menu");
        printf("  1.  Multiply matrices (manual entry)\n");
        printf("  2.  Benchmark (sweep sizes)\n");
        printf("  0.  Exit\n");
        printf("\n  Choice: ");
        fflush(stdout);

        int choice = -1;
        if (scanf("%d", &choice) != 1) choice = -1;
        flushStdin();
        printf("\n");

        if (choice == 0) {
            printf("  Goodbye!\n\n");
            break;
        }

        if (choice == 1) {
            int M = 0, K = 0, K2 = 0, N = 0;
            printf("  Enter A dimensions (rows cols): ");
            fflush(stdout);
            if (scanf("%d %d", &M, &K) != 2) { flushStdin(); printf("  ! Bad input.\n"); waitEnter(); tui_header(); continue; }
            flushStdin();

            printf("  Enter B dimensions (rows cols): ");
            fflush(stdout);
            if (scanf("%d %d", &K2, &N) != 2) { flushStdin(); printf("  ! Bad input.\n"); waitEnter(); tui_header(); continue; }
            flushStdin();

            if (K != K2) {
                printf("  ! Inner dimensions must match (A cols == B rows).\n");
                waitEnter(); tui_header(); continue;
            }
            if (M <= 0 || N <= 0 || K <= 0 || M > 16384 || N > 16384 || K > 16384) {
                printf("  ! Dimensions must be in [1, 16384].\n");
                waitEnter(); tui_header(); continue;
            }

            tui_section("Data Ingest");
            float *hA = ingestMatrix(M, K, "A");
            float *hB = ingestMatrix(K, N, "B");
            float *hC = (float *)malloc((size_t)M * N * sizeof(float));
            if (!hC) { fprintf(stderr, "malloc failed\n"); free(hA); free(hB); continue; }

            if (M <= MAX_SHOW && K <= MAX_SHOW) { printf("\n"); tui_printMatrix(hA, M, K, "A"); }
            if (K <= MAX_SHOW && N <= MAX_SHOW) { printf("\n"); tui_printMatrix(hB, K, N, "B"); }

            tui_section("Computing on GPU");
            printf("  Launching kernels...\n");
            fflush(stdout);

            Result r = runOnGPU(hA, hB, hC, M, N, K);
            displayResult(&r, hC);

            free(hA); free(hB); free(hC);

        } else if (choice == 2) {
            runBenchmark();

        } else {
            printf("  ! Invalid choice -- enter 0, 1, or 2.\n");
        }

        waitEnter();
        tui_header();
    }

    return 0;
}
