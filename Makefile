TARGET := matrix_mul
NVCC := nvcc
CXXFLAGS := -O3 -std=c++17
NVCCFLAGS := -O3 -std=c++17 -lineinfo

SRC := main.cu cpu_impl.cpp gpu_kernels.cu

all: $(TARGET)

$(TARGET): $(SRC) matrix_utils.h
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	.\$(TARGET) 1024 1024 1024

clean:
	del /Q $(TARGET).exe 2>nul || exit 0

.PHONY: all run clean
