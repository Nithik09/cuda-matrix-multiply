#ifndef MATRIX_UTILS_H
#define MATRIX_UTILS_H

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__        \
                      << " -> " << cudaGetErrorString(err__) << std::endl;      \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

struct MatrixDims {
    int rows;
    int cols;
};

struct RunConfig {
    int n = 1024;
    int m = 1024;
    int p = 1024;
    bool print_matrices = false;
    bool run_fp16 = false;
};

inline std::size_t matrix_element_count(int rows, int cols) {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
}

inline void fill_random(std::vector<float>& matrix, unsigned int seed = 1234U) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (float& value : matrix) {
        value = distribution(generator);
    }
}

inline void zero_fill(std::vector<float>& matrix) {
    std::fill(matrix.begin(), matrix.end(), 0.0f);
}

inline void print_matrix(const std::vector<float>& matrix, int rows, int cols,
                         const std::string& name, int max_rows = 8,
                         int max_cols = 8) {
    std::cout << name << " (" << rows << "x" << cols << ")" << std::endl;
    if (rows > max_rows || cols > max_cols) {
        std::cout << "  skipped: matrix is larger than " << max_rows << "x"
                  << max_cols << std::endl;
        return;
    }

    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            std::cout << std::setw(10)
                      << matrix[static_cast<std::size_t>(row) * cols + col]
                      << ' ';
        }
        std::cout << std::endl;
    }
}

inline bool verify_result(const std::vector<float>& reference,
                          const std::vector<float>& candidate, int rows,
                          int cols, float atol = 1.0e-3f,
                          float rtol = 1.0e-3f) {
    const std::size_t count = matrix_element_count(rows, cols);
    for (std::size_t idx = 0; idx < count; ++idx) {
        const float ref = reference[idx];
        const float got = candidate[idx];
        const float diff = std::fabs(ref - got);
        const float bound = atol + rtol * std::fabs(ref);
        if (diff > bound) {
            const int row = static_cast<int>(idx / cols);
            const int col = static_cast<int>(idx % cols);
            std::cerr << "Verification failed at (" << row << ", " << col
                      << "): reference=" << ref << ", got=" << got
                      << ", diff=" << diff << ", bound=" << bound
                      << std::endl;
            return false;
        }
    }
    return true;
}

inline std::vector<__half> to_half_vector(const std::vector<float>& input) {
    std::vector<__half> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        output[i] = __float2half(input[i]);
    }
    return output;
}

inline std::vector<float> to_float_vector(const std::vector<__half>& input) {
    std::vector<float> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        output[i] = __half2float(input[i]);
    }
    return output;
}

class CpuTimer {
public:
    void start() { start_ = std::chrono::high_resolution_clock::now(); }

    double stop_ms() const {
        const auto end = std::chrono::high_resolution_clock::now();
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                end - start_);
        return elapsed.count();
    }

private:
    std::chrono::high_resolution_clock::time_point start_;
};

class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    void start(cudaStream_t stream = nullptr) {
        CUDA_CHECK(cudaEventRecord(start_, stream));
    }

    float stop_ms(cudaStream_t stream = nullptr) {
        CUDA_CHECK(cudaEventRecord(stop_, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_, stop_));
        return elapsed_ms;
    }

private:
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
};

inline void print_device_properties() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::cerr << "No CUDA-capable GPU detected." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout << "GPU Device: " << prop.name << std::endl;
    std::cout << "  Compute capability: " << prop.major << "." << prop.minor
              << std::endl;
    std::cout << "  Global memory: "
              << static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0)
              << " MiB" << std::endl;
    std::cout << "  Shared memory per block: "
              << static_cast<double>(prop.sharedMemPerBlock) / 1024.0 << " KiB"
              << std::endl;
    std::cout << "  Max threads per block: " << prop.maxThreadsPerBlock
              << std::endl;
    std::cout << "  Warp size: " << prop.warpSize << std::endl;
    std::cout << "  Multiprocessors: " << prop.multiProcessorCount
              << std::endl;
}

inline std::string usage_text(const char* program_name) {
    std::ostringstream out;
    out << "Usage:\n"
        << "  " << program_name << " [N M P] [--print] [--fp16]\n"
        << "  " << program_name << " --n <rowsA> --m <colsA_rowsB> --p <colsB>"
        << " [--print] [--fp16]\n\n"
        << "Examples:\n"
        << "  " << program_name << " 1024 1024 1024\n"
        << "  " << program_name << " --n 2048 --m 1024 --p 1536 --fp16\n";
    return out.str();
}

inline RunConfig parse_args(int argc, char** argv) {
    RunConfig config;
    std::vector<int> positional_dims;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--print") {
            config.print_matrices = true;
        } else if (arg == "--fp16") {
            config.run_fp16 = true;
        } else if (arg == "--n" || arg == "--m" || arg == "--p") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value after " << arg << std::endl;
                std::cerr << usage_text(argv[0]);
                std::exit(EXIT_FAILURE);
            }
            const int value = std::stoi(argv[++i]);
            if (value <= 0) {
                std::cerr << "Matrix dimensions must be positive integers."
                          << std::endl;
                std::exit(EXIT_FAILURE);
            }
            if (arg == "--n") {
                config.n = value;
            } else if (arg == "--m") {
                config.m = value;
            } else {
                config.p = value;
            }
        } else if (arg == "--help" || arg == "-h") {
            std::cout << usage_text(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else {
            positional_dims.push_back(std::stoi(arg));
        }
    }

    if (!positional_dims.empty()) {
        if (positional_dims.size() != 3) {
            std::cerr << "Provide exactly three positional dimensions: N M P."
                      << std::endl;
            std::cerr << usage_text(argv[0]);
            std::exit(EXIT_FAILURE);
        }
        config.n = positional_dims[0];
        config.m = positional_dims[1];
        config.p = positional_dims[2];
    }

    return config;
}

void cpu_matrix_multiply(const float* a, const float* b, float* c, int n, int m,
                         int p);

float launch_naive_kernel(const float* d_a, const float* d_b, float* d_c, int n,
                          int m, int p, int block_size);

float launch_tiled_kernel(const float* d_a, const float* d_b, float* d_c, int n,
                          int m, int p, int block_size);

float launch_fp16_tiled_kernel(const __half* d_a, const __half* d_b, __half* d_c,
                               int n, int m, int p, int block_size);

bool fp16_supported();

#endif
