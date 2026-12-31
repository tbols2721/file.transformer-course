#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#define COUNT 4

struct Shape { size_t rows; size_t cols; };
static int square(int x) { return x * x; }

int main(void) {
    struct Shape shape = {2, 3};
    int sum = 0;
    for (int i = 0; i < COUNT; ++i) sum += square(i);
    uint16_t raw_half_storage = 0;
    printf("struct: rows=%zu cols=%zu\n", shape.rows, shape.cols);
    printf("function: square(3)=%d\n", square(3));
    printf("loop: sum of squares=%d\n", sum);
    printf("formats: int=%d float=%.2f size_t=%zu\n", 7, 1.25, sizeof(shape));
    printf("macro: COUNT=%d\n", COUNT);
    printf("half storage=%zu bytes; integer bits are not half arithmetic\n",
           sizeof(raw_half_storage));
    return 0;
}
