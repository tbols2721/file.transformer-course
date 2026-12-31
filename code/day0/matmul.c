/* Teaching kernel: row-major float32 arrays; callers own all storage.
 * a, b, out must each hold n*n floats; out must not overlap either input.
 * This function is intentionally naive: i,j,k order, no BLAS or threading.
 */
#include <stddef.h>
#include <stdint.h>

int matmul(const float *a, const float *b, float *out, size_t n) {
    if (a == NULL || b == NULL || out == NULL || n == 0 ||
        n > SIZE_MAX / n || n * n > SIZE_MAX / sizeof(float)) return -1;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (size_t k = 0; k < n; ++k)
                sum += a[i*n + k] * b[k*n + j];
            out[i*n + j] = sum;
        }
    }
    return 0;
}
