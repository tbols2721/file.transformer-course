#include <stddef.h>
#include <stdio.h>

int main(void) {
    printf("type      bytes\n");
    printf("char      %zu\n", sizeof(char));
    printf("int       %zu\n", sizeof(int));
    printf("float     %zu\n", sizeof(float));
    printf("double    %zu\n", sizeof(double));
    printf("size_t    %zu\n", sizeof(size_t));
    printf("pointer   %zu\n", sizeof(void *));
    return 0;
}
