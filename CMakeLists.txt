cmake_minimum_required(VERSION 3.21)
project(cuda_matrix_multiply LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(ENABLE_NATIVE_ARCH "Build for the local GPU architecture" OFF)

if(ENABLE_NATIVE_ARCH)
    set(CMAKE_CUDA_ARCHITECTURES native)
else()
    set(CMAKE_CUDA_ARCHITECTURES 60 70 75 80 86)
endif()

add_executable(cuda_matrix_multiply
    main.cu
    cpu_impl.cpp
    gpu_kernels.cu
)

target_include_directories(cuda_matrix_multiply PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(cuda_matrix_multiply PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -lineinfo>
)
