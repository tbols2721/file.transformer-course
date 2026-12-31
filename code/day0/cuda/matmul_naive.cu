#include "common.cuh"
__global__ void matmul(const float* a,const float* b,float* c,int n) {
  int col=blockIdx.x*blockDim.x+threadIdx.x;
  int row=blockIdx.y*blockDim.y+threadIdx.y;
  if(row<n && col<n) {
    float sum=0.0f;
    for(int k=0;k<n;++k) sum+=a[row*n+k]*b[k*n+col];
    c[row*n+col]=sum;
  }
}
int main(int argc,char** argv) {
  if(argc>2) return 2;
  int n=argc>1?argument(argv[1],1024):512; size_t count=size_t(n)*n,bytes=count*sizeof(float);
  float *a,*b,*c; CHECK(cudaMallocManaged(&a,bytes)); CHECK(cudaMallocManaged(&b,bytes)); CHECK(cudaMallocManaged(&c,bytes));
  // Distinct rows/columns, with exactly representable answers; full output checked.
  for(int row=0;row<n;++row) for(int col=0;col<n;++col) {
    a[row*n+col]=float(row%7+1)*0.25f; b[row*n+col]=float(col%5+1)*0.5f;
  }
  dim3 threads(16,16),blocks((n+15)/16,(n+15)/16);
  float ms=measure([&] { matmul<<<blocks,threads>>>(a,b,c,n); },10);
  CHECK(cudaDeviceSynchronize()); int wrong=0;
  for(int row=0;row<n;++row) for(int col=0;col<n;++col)
    if(c[row*n+col]!=n*float(row%7+1)*float(col%5+1)*0.125f) ++wrong;
  double gflops=2.0*n*n*n/(ms*1e6);
  // GB/s here counts minimum input/output bytes, NOT actual DRAM traffic.
  std::printf("matmul_naive n=%d block=16x16 wrong=%d ms=%.6f GFLOP/s=%.2f min_GB/s=%.2f percent_of_98TF=%.3f\n",n,wrong,ms,gflops,3.0*bytes/(ms*1e6),100*gflops/98000);
  CHECK(cudaFree(a)); CHECK(cudaFree(b)); CHECK(cudaFree(c)); return wrong?1:0;
}
