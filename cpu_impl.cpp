#include "matrix_utils.h"

void cpu_matrix_multiply(const float* a, const float* b, float* c, int n, int m,
                         int p) {
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < p; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < m; ++k) {
                sum += a[static_cast<std::size_t>(row) * m + k] *
                       b[static_cast<std::size_t>(k) * p + col];
            }
            c[static_cast<std::size_t>(row) * p + col] = sum;
        }
    }
}
