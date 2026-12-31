#include <stddef.h>
#include <stdio.h>

int main(void) {
    int a[4] = {10, 20, 30, 40};
    int *p = a;
    printf("a=%p p=%p\n", (void *)a, (void *)p);
    int indexed = p[1], dereferenced = *(p+1);
    printf("p[1]=%d *(p+1)=%d equal=%d\n", indexed, dereferenced, indexed == dereferenced);
    printf("element stride=%zu bytes, array=%zu bytes, pointer=%zu bytes\n",
           sizeof(*p), sizeof(a), sizeof(p));
    p[1] = 21;
    printf("after p[1]=21: a[1]=%d\n", a[1]);
    return 0;
}
