/**
 * Theme 9: Sparse Matrix-Vector Multiplication (CSR) on GPU
 *
 * Implements and benchmarks:
 *   1. CPU reference CSR SpMV (for exact correctness verification)
 *   2. Scalar CSR SpMV kernel (1 thread per row)
 *   3. Vector CSR SpMV kernel (1 warp = 32 threads per row + __shfl_down_sync)
 *
 * Compile with nvcc (if CUDA Toolkit is installed):
 *   nvcc -O3 -arch=sm_86 spmv_csr.cu -o spmv_csr
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// 1. Scalar CSR Kernel: One thread per matrix row
// ---------------------------------------------------------------------------
__global__ void spmv_csr_scalar(
    int num_rows,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const float* __restrict__ values,
    const float* __restrict__ x,
    float* __restrict__ y)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float sum = 0.0f;
        int row_start = row_ptr[row];
        int row_end   = row_ptr[row + 1];
        for (int j = row_start; j < row_end; ++j) {
            sum += values[j] * x[col_idx[j]];
        }
        y[row] = sum;
    }
}

// ---------------------------------------------------------------------------
// 2. Vector CSR Kernel: One warp (32 threads) per matrix row
// ---------------------------------------------------------------------------
__global__ void spmv_csr_vector(
    int num_rows,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const float* __restrict__ values,
    const float* __restrict__ x,
    float* __restrict__ y)
{
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id    = global_tid >> 5;   // global warp index = row index
    int lane       = threadIdx.x & 31;  // lane within warp [0, 31]

    if (warp_id < num_rows) {
        int row_start = row_ptr[warp_id];
        int row_end   = row_ptr[warp_id + 1];

        float sum = 0.0f;
        // Coalesced reads across warp lanes
        for (int j = row_start + lane; j < row_end; j += 32) {
            sum += values[j] * x[col_idx[j]];
        }

        // Warp-level butterfly reduction using shuffle
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }

        if (lane == 0) {
            y[warp_id] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Reference CSR SpMV
// ---------------------------------------------------------------------------
void spmv_csr_cpu(
    int num_rows,
    const int* row_ptr,
    const int* col_idx,
    const float* values,
    const float* x,
    float* y)
{
    for (int r = 0; r < num_rows; ++r) {
        double sum = 0.0;
        for (int j = row_ptr[r]; j < row_ptr[r + 1]; ++j) {
            sum += static_cast<double>(values[j]) * static_cast<double>(x[col_idx[j]]);
        }
        y[r] = static_cast<float>(sum);
    }
}

struct CSRMatrix {
    int rows;
    int cols;
    int nnz;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<float> values;
};

CSRMatrix generate_uniform_csr(int rows, int cols, int nnz_per_row, unsigned seed) {
    CSRMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.row_ptr.resize(rows + 1);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> col_dist(0, cols - 1);
    std::uniform_real_distribution<float> val_dist(-1.0f, 1.0f);

    int stride = std::max(1, cols / std::max(1, nnz_per_row));
    m.row_ptr[0] = 0;
    for (int r = 0; r < rows; ++r) {
        int count = std::min(cols, nnz_per_row);
        int base_col = (r * 7) % cols;
        for (int k = 0; k < count; ++k) {
            int c = (base_col + k * stride + (rng() % std::max(1, stride))) % cols;
            m.col_idx.push_back(c);
            m.values.push_back(val_dist(rng));
        }
        m.row_ptr[r + 1] = static_cast<int>(m.col_idx.size());
    }
    m.nnz = static_cast<int>(m.col_idx.size());
    return m;
}

CSRMatrix generate_skewed_csr(int rows, int cols, unsigned seed) {
    CSRMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.row_ptr.resize(rows + 1);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> val_dist(-1.0f, 1.0f);

    m.row_ptr[0] = 0;
    for (int r = 0; r < rows; ++r) {
        // 2% heavy "hub" rows (4096 non-zeros), 98% short rows (8 non-zeros)
        int count = (r % 50 == 0) ? std::min(cols, 4096) : std::min(cols, 8);
        int step = std::max(1, cols / count);
        for (int k = 0; k < count; ++k) {
            int c = (r + k * step) % cols;
            m.col_idx.push_back(c);
            m.values.push_back(val_dist(rng));
        }
        m.row_ptr[r + 1] = static_cast<int>(m.col_idx.size());
    }
    m.nnz = static_cast<int>(m.col_idx.size());
    return m;
}

void benchmark_matrix(const char* name, const CSRMatrix& mat, int runs = 50) {
    std::vector<float> h_x(mat.cols, 1.0f);
    for (int i = 0; i < mat.cols; ++i) h_x[i] = 0.5f + 0.001f * (i % 100);

    std::vector<float> h_y_cpu(mat.rows, 0.0f);
    std::vector<float> h_y_scalar(mat.rows, 0.0f);
    std::vector<float> h_y_vector(mat.rows, 0.0f);

    auto t0 = std::chrono::high_resolution_clock::now();
    spmv_csr_cpu(mat.rows, mat.row_ptr.data(), mat.col_idx.data(), mat.values.data(), h_x.data(), h_y_cpu.data());
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int *d_row_ptr, *d_col_idx;
    float *d_values, *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_row_ptr, (mat.rows + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_idx, mat.nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_values, mat.nnz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, mat.cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, mat.rows * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_row_ptr, mat.row_ptr.data(), (mat.rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, mat.col_idx.data(), mat.nnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_values, mat.values.data(), mat.nnz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), mat.cols * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int block_size = 256;

    // --- Scalar CSR ---
    int grid_scalar = (mat.rows + block_size - 1) / block_size;
    spmv_csr_scalar<<<grid_scalar, block_size>>>(mat.rows, d_row_ptr, d_col_idx, d_values, d_x, d_y);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < runs; ++i) {
        spmv_csr_scalar<<<grid_scalar, block_size>>>(mat.rows, d_row_ptr, d_col_idx, d_values, d_x, d_y);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float scalar_total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&scalar_total_ms, start, stop));
    double scalar_ms = scalar_total_ms / runs;
    CUDA_CHECK(cudaMemcpy(h_y_scalar.data(), d_y, mat.rows * sizeof(float), cudaMemcpyDeviceToHost));

    // --- Vector CSR (32 threads per row -> 8 warps per 256-thread block) ---
    int warps_per_block = block_size / 32;
    int grid_vector = (mat.rows + warps_per_block - 1) / warps_per_block;
    spmv_csr_vector<<<grid_vector, block_size>>>(mat.rows, d_row_ptr, d_col_idx, d_values, d_x, d_y);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < runs; ++i) {
        spmv_csr_vector<<<grid_vector, block_size>>>(mat.rows, d_row_ptr, d_col_idx, d_values, d_x, d_y);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float vector_total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&vector_total_ms, start, stop));
    double vector_ms = vector_total_ms / runs;
    CUDA_CHECK(cudaMemcpy(h_y_vector.data(), d_y, mat.rows * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify correctness against CPU
    float max_err_scalar = 0.0f, max_err_vector = 0.0f;
    for (int r = 0; r < mat.rows; ++r) {
        max_err_scalar = fmaxf(max_err_scalar, fabsf(h_y_cpu[r] - h_y_scalar[r]));
        max_err_vector = fmaxf(max_err_vector, fabsf(h_y_cpu[r] - h_y_vector[r]));
    }

    // Bytes transferred: values(4*nnz) + col_idx(4*nnz) + x_gather(4*nnz) + row_ptr(4*(rows+1)) + y(4*rows)
    double bytes = (12.0 * mat.nnz + 8.0 * mat.rows + 4.0);
    double flops = 2.0 * mat.nnz;

    printf("%-20s | %6dx%-6d | %9d | CPU: %7.3f ms | Scalar: %6.4f ms (%5.1f GB/s, %5.2f GF/s, err=%.1e) | Vector: %6.4f ms (%5.1f GB/s, %5.2f GF/s, err=%.1e) | Speedup: %.2fx\n",
           name, mat.rows, mat.cols, mat.nnz, cpu_ms,
           scalar_ms, bytes / (scalar_ms * 1e6), flops / (scalar_ms * 1e6), max_err_scalar,
           vector_ms, bytes / (vector_ms * 1e6), flops / (vector_ms * 1e6), max_err_vector,
           scalar_ms / vector_ms);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_row_ptr));
    CUDA_CHECK(cudaFree(d_col_idx));
    CUDA_CHECK(cudaFree(d_values));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, Global Mem: %.0f MB)\n\n",
           prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0));

    benchmark_matrix("Short (8 nnz/row)",   generate_uniform_csr(131072, 131072, 8, 42));
    benchmark_matrix("Medium (64 nnz/row)", generate_uniform_csr(32768, 32768, 64, 43));
    benchmark_matrix("Long (512 nnz/row)",  generate_uniform_csr(16384, 16384, 512, 44));
    benchmark_matrix("VLong (2048 nnz/row)",generate_uniform_csr(8192, 8192, 2048, 45));
    benchmark_matrix("Skewed (Hubs 4096)",  generate_skewed_csr(32768, 32768, 46));
    return 0;
}
