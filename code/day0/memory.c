#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    int local[4] = {10, 20, 30, 40};
    int *heap = malloc(sizeof(local));
    if (heap == NULL) { fputs("allocation failed\n", stderr); return 1; }
    memcpy(heap, local, sizeof(local));
    printf("automatic local[1]=%d, allocated heap[1]=%d\n", local[1], heap[1]);
    if (argc == 2 && strcmp(argv[1], "--leak") == 0) {
        puts("intentional leak: skipped free(heap)");
        return 0;
    }
    free(heap);
    puts("free(heap) done; do not dereference heap now");
    return 0;
}
