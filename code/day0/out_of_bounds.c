#include <stdio.h>
int main(void) {
    int a[4] = {10, 20, 30, 40};
    volatile int index = 4;
    printf("invalid read: %d\n", a[index]);
    return 0;
}
