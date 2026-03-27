#include "matrix_utils.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

struct DeviceBuffersFloat {
    float* a = nullptr;
    float* b = nullptr;
    float* c = nullptr;

    ~DeviceBuffersFloat() {
        cudaFree(a);
        cudaFree(b);
        cudaFree(c);
    }
};

struct DeviceBuffersHalf {
    __half* a = nullptr;
    __half* b = nullptr;
    __half* c = nullptr;

    ~DeviceBuffersHalf() {
        cudaFree(a);
        cudaFree(b);
        cudaFree(c);
    }
};

void print_summary_line(const std::string& label, double time_ms,
                        double cpu_ms) {
    std::cout << std::left << std::setw(24) << label << std::right
              << std::setw(12) << std::fixed << std::setprecision(3) << time_ms
              << " ms";
    if (cpu_ms > 0.0) {
        std::cout << std::setw(14) << std::setprecision(2) << (cpu_ms / time_ms)
                  << "x";
    }
    std::cout << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    const RunConfig config = parse_args(argc, argv);

    std::cout << "Matrix multiplication: (" << config.n << "x" << config.m
              << ") * (" << config.m << "x" << config.p << ")" << std::endl;
    print_device_properties();
    std::cout << std::endl;

    const std::size_t size_a = matrix_element_count(config.n, config.m);
    const std::size_t size_b = matrix_element_count(config.m, config.p);
    const std::size_t size_c = matrix_element_count(config.n, config.p);

    std::vector<float> h_a(size_a);
    std::vector<float> h_b(size_b);
    std::vector<float> h_c_cpu(size_c);
    std::vector<float> h_c_gpu(size_c);

    fill_random(h_a, 1234U);
    fill_random(h_b, 4321U);
    zero_fill(h_c_cpu);
    zero_fill(h_c_gpu);

    if (config.print_matrices) {
        print_matrix(h_a, config.n, config.m, "A");
        print_matrix(h_b, config.m, config.p, "B");
    }

    CpuTimer cpu_timer;
    cpu_timer.start();
    cpu_matrix_multiply(h_a.data(), h_b.data(), h_c_cpu.data(), config.n,
                        config.m, config.p);
    const double cpu_time_ms = cpu_timer.stop_ms();

    DeviceBuffersFloat device{};
    CUDA_CHECK(cudaMalloc(&device.a, size_a * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device.b, size_b * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device.c, size_c * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(device.a, h_a.data(), size_a * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device.b, h_b.data(), size_b * sizeof(float),
                          cudaMemcpyHostToDevice));

    const std::vector<int> block_sizes = {8, 16, 32};
    float best_tiled_time = std::numeric_limits<float>::max();
    int best_tiled_block = 0;

    std::cout << "Timing summary" << std::endl;
    std::cout << std::left << std::setw(24) << "Implementation" << std::right
              << std::setw(12) << "Time" << std::setw(14) << "Speedup"
              << std::endl;

    print_summary_line("CPU reference", cpu_time_ms, 0.0);

    CUDA_CHECK(cudaMemset(device.c, 0, size_c * sizeof(float)));
    const float naive_time_ms =
        launch_naive_kernel(device.a, device.b, device.c, config.n, config.m,
                            config.p, 16);
    CUDA_CHECK(cudaMemcpy(h_c_gpu.data(), device.c, size_c * sizeof(float),
                          cudaMemcpyDeviceToHost));
    const bool naive_ok =
        verify_result(h_c_cpu, h_c_gpu, config.n, config.p, 1.0e-3f, 1.0e-3f);
    print_summary_line("GPU naive (16x16)", naive_time_ms, cpu_time_ms);
    std::cout << "  verification: " << (naive_ok ? "PASS" : "FAIL")
              << std::endl;

    for (int block_size : block_sizes) {
        CUDA_CHECK(cudaMemset(device.c, 0, size_c * sizeof(float)));
        const float tiled_time_ms =
            launch_tiled_kernel(device.a, device.b, device.c, config.n,
                                config.m, config.p, block_size);
        CUDA_CHECK(cudaMemcpy(h_c_gpu.data(), device.c, size_c * sizeof(float),
                              cudaMemcpyDeviceToHost));
        const bool tiled_ok =
            verify_result(h_c_cpu, h_c_gpu, config.n, config.p, 1.0e-3f,
                          1.0e-3f);

        std::ostringstream label;
        label << "GPU tiled (" << block_size << "x" << block_size << ")";
        print_summary_line(label.str(), tiled_time_ms, cpu_time_ms);
        std::cout << "  verification: " << (tiled_ok ? "PASS" : "FAIL")
                  << std::endl;

        if (tiled_ok && tiled_time_ms < best_tiled_time) {
            best_tiled_time = tiled_time_ms;
            best_tiled_block = block_size;
        }
    }

    if (best_tiled_block != 0) {
        std::cout << "Best tiled block size: " << best_tiled_block << "x"
                  << best_tiled_block << " (" << best_tiled_time << " ms)"
                  << std::endl;
    }

    if (config.run_fp16) {
        std::cout << std::endl << "FP16 benchmark" << std::endl;
        if (!fp16_supported()) {
            std::cout
                << "  skipped: active GPU does not support native FP16 kernels"
                << std::endl;
        } else {
            const std::vector<__half> h_a_half = to_half_vector(h_a);
            const std::vector<__half> h_b_half = to_half_vector(h_b);

            DeviceBuffersHalf device_half{};
            CUDA_CHECK(cudaMalloc(&device_half.a, size_a * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&device_half.b, size_b * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&device_half.c, size_c * sizeof(__half)));

            CUDA_CHECK(cudaMemcpy(device_half.a, h_a_half.data(),
                                  size_a * sizeof(__half),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(device_half.b, h_b_half.data(),
                                  size_b * sizeof(__half),
                                  cudaMemcpyHostToDevice));

            std::vector<__half> h_c_half(size_c);
            CUDA_CHECK(cudaMemset(device_half.c, 0, size_c * sizeof(__half)));

            const int fp16_block = best_tiled_block != 0 ? best_tiled_block : 16;
            const float fp16_time_ms = launch_fp16_tiled_kernel(
                device_half.a, device_half.b, device_half.c, config.n,
                config.m, config.p, fp16_block);
            CUDA_CHECK(cudaMemcpy(h_c_half.data(), device_half.c,
                                  size_c * sizeof(__half),
                                  cudaMemcpyDeviceToHost));

            const std::vector<float> h_c_fp16 = to_float_vector(h_c_half);
            const bool fp16_ok = verify_result(h_c_cpu, h_c_fp16, config.n,
                                               config.p, 5.0e-2f, 5.0e-2f);

            print_summary_line("GPU tiled FP16", fp16_time_ms, cpu_time_ms);
            std::cout << "  verification: "
                      << (fp16_ok ? "PASS" : "FAIL (expected looser tolerance)")
                      << std::endl;
        }
    }

    if (config.print_matrices) {
        print_matrix(h_c_cpu, config.n, config.p, "CPU result");
        print_matrix(h_c_gpu, config.n, config.p, "Last GPU result");
    }

    return 0;
}
