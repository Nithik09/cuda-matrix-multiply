#include "matrix_utils.h"

#include <iostream>
#include <stdexcept>

namespace {

__global__ void naive_matrix_mul_kernel(const float* a, const float* b, float* c,
                                        int n, int m, int p) {
    // 2D thread mapping: each thread owns a single output element C[row, col].
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= p) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < m; ++k) {
        sum += a[static_cast<std::size_t>(row) * m + k] *
               b[static_cast<std::size_t>(k) * p + col];
    }
    c[static_cast<std::size_t>(row) * p + col] = sum;
}

template <int TILE>
__global__ void tiled_matrix_mul_kernel(const float* a, const float* b, float* c,
                                        int n, int m, int p) {
    // Shared memory stages a tile of A and B, reducing global memory traffic.
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE + 1];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    const int tile_count = (m + TILE - 1) / TILE;
    for (int tile_idx = 0; tile_idx < tile_count; ++tile_idx) {
        const int tiled_col_a = tile_idx * TILE + threadIdx.x;
        const int tiled_row_b = tile_idx * TILE + threadIdx.y;

        // Consecutive threads load consecutive columns to keep global accesses
        // coalesced for both A and B.
        tile_a[threadIdx.y][threadIdx.x] =
            (row < n && tiled_col_a < m)
                ? a[static_cast<std::size_t>(row) * m + tiled_col_a]
                : 0.0f;

        // The +1 padding on tile_b reduces shared-memory bank conflicts when
        // threads walk down a column during the multiply-accumulate loop.
        tile_b[threadIdx.y][threadIdx.x] =
            (tiled_row_b < m && col < p)
                ? b[static_cast<std::size_t>(tiled_row_b) * p + col]
                : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < p) {
        c[static_cast<std::size_t>(row) * p + col] = sum;
    }
}

template <int TILE>
__global__ void tiled_matrix_mul_kernel_fp16(const __half* a, const __half* b,
                                             __half* c, int n, int m, int p) {
    __shared__ __half tile_a[TILE][TILE];
    __shared__ __half tile_b[TILE][TILE + 1];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    const int tile_count = (m + TILE - 1) / TILE;
    for (int tile_idx = 0; tile_idx < tile_count; ++tile_idx) {
        const int tiled_col_a = tile_idx * TILE + threadIdx.x;
        const int tiled_row_b = tile_idx * TILE + threadIdx.y;

        tile_a[threadIdx.y][threadIdx.x] =
            (row < n && tiled_col_a < m)
                ? a[static_cast<std::size_t>(row) * m + tiled_col_a]
                : __float2half(0.0f);
        tile_b[threadIdx.y][threadIdx.x] =
            (tiled_row_b < m && col < p)
                ? b[static_cast<std::size_t>(tiled_row_b) * p + col]
                : __float2half(0.0f);

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum += __half2float(tile_a[threadIdx.y][k]) *
                   __half2float(tile_b[k][threadIdx.x]);
        }

        __syncthreads();
    }

    if (row < n && col < p) {
        c[static_cast<std::size_t>(row) * p + col] = __float2half(sum);
    }
}

template <typename Launcher>
float time_gpu_launcher(Launcher&& launcher) {
    GpuTimer timer;
    timer.start();
    launcher();
    CUDA_CHECK(cudaGetLastError());
    return timer.stop_ms();
}

template <int TILE>
float launch_tiled_dispatch(const float* d_a, const float* d_b, float* d_c, int n,
                            int m, int p) {
    const dim3 block(TILE, TILE);
    const dim3 grid((p + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    return time_gpu_launcher([&] {
        tiled_matrix_mul_kernel<TILE><<<grid, block>>>(d_a, d_b, d_c, n, m, p);
    });
}

template <int TILE>
float launch_fp16_dispatch(const __half* d_a, const __half* d_b, __half* d_c,
                           int n, int m, int p) {
    const dim3 block(TILE, TILE);
    const dim3 grid((p + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    return time_gpu_launcher([&] {
        tiled_matrix_mul_kernel_fp16<TILE><<<grid, block>>>(d_a, d_b, d_c, n, m,
                                                            p);
    });
}

}  // namespace

float launch_naive_kernel(const float* d_a, const float* d_b, float* d_c, int n,
                          int m, int p, int block_size) {
    const dim3 block(block_size, block_size);
    const dim3 grid((p + block.x - 1) / block.x, (n + block.y - 1) / block.y);
    return time_gpu_launcher([&] {
        naive_matrix_mul_kernel<<<grid, block>>>(d_a, d_b, d_c, n, m, p);
    });
}

float launch_tiled_kernel(const float* d_a, const float* d_b, float* d_c, int n,
                          int m, int p, int block_size) {
    switch (block_size) {
        case 8:
            return launch_tiled_dispatch<8>(d_a, d_b, d_c, n, m, p);
        case 16:
            return launch_tiled_dispatch<16>(d_a, d_b, d_c, n, m, p);
        case 32:
            return launch_tiled_dispatch<32>(d_a, d_b, d_c, n, m, p);
        default:
            throw std::runtime_error("Supported tiled block sizes are 8, 16, 32.");
    }
}

bool fp16_supported() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    return prop.major > 5 || (prop.major == 5 && prop.minor >= 3);
}

float launch_fp16_tiled_kernel(const __half* d_a, const __half* d_b, __half* d_c,
                               int n, int m, int p, int block_size) {
    if (!fp16_supported()) {
        throw std::runtime_error(
            "FP16 path requires compute capability 5.3 or newer.");
    }

    switch (block_size) {
        case 8:
            return launch_fp16_dispatch<8>(d_a, d_b, d_c, n, m, p);
        case 16:
            return launch_fp16_dispatch<16>(d_a, d_b, d_c, n, m, p);
        case 32:
            return launch_fp16_dispatch<32>(d_a, d_b, d_c, n, m, p);
        default:
            throw std::runtime_error("Supported FP16 block sizes are 8, 16, 32.");
    }
}
