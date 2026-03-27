# CUDA Matrix Multiplication

This project implements high-performance matrix multiplication `C = A x B` for arbitrary shapes:

- `A`: `N x M`
- `B`: `M x P`
- `C`: `N x P`

It includes:

- A CPU reference implementation
- A naive CUDA kernel where each thread computes one output element
- A tiled CUDA kernel using shared memory
- Optional FP16 tiled execution on supported GPUs
- Timing, verification, speedup reporting, and block-size comparison

## Files

- `main.cu`: entry point, CLI parsing, benchmarking, device info
- `matrix_utils.h`: helpers, timers, verification, declarations
- `cpu_impl.cpp`: CPU matrix multiplication
- `gpu_kernels.cu`: naive, tiled, and FP16 CUDA kernels
- `CMakeLists.txt`: CMake build
- `Makefile`: direct `nvcc` build

## Build

### With `nvcc`

```powershell
nvcc -O3 -std=c++17 -lineinfo main.cu cpu_impl.cpp gpu_kernels.cu -o matrix_mul
```

### With CMake

```powershell
cmake -S . -B build
cmake --build build --config Release
```

## Run

Default sizes are `1024 x 1024` by `1024 x 1024`.

```powershell
.\matrix_mul.exe
.\matrix_mul.exe 2048 1024 1536
.\matrix_mul.exe --n 2048 --m 1024 --p 1536 --fp16
.\matrix_mul.exe 8 8 8 --print
```

## Notes

- The tiled kernel uses `8x8`, `16x16`, and `32x32` blocks to compare performance.
- Shared memory is used to cache tiles of `A` and `B`, reducing repeated global loads.
- The `tile_b` shared-memory array includes one column of padding to help avoid bank conflicts.
- Boundary checks protect partial tiles when matrix sizes are not multiples of the tile size.
