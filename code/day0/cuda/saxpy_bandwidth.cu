#include "common.cuh"
__global__ void saxpy(const float* x, const float* y, float* out, int n) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  if(i<n) out[i]=2.0f*x[i]+y[i];
}
int main(int argc,char** argv) {
  if(argc>2) return 2;
  int n=argc>1?argument(argv[1],1<<26):1<<24; size_t bytes=size_t(n)*sizeof(float);
  float *x,*y,*out; CHECK(cudaMallocManaged(&x,bytes)); CHECK(cudaMallocManaged(&y,bytes)); CHECK(cudaMallocManaged(&out,bytes));
  for(int i=0;i<n;++i) { x[i]=(i%97)*0.25f; y[i]=(i%19)*0.5f; }
  float ms=measure([&] { saxpy<<<(n+255)/256,256>>>(x,y,out,n); });
  CHECK(cudaDeviceSynchronize()); int wrong=0;
  for(int i=0;i<n;++i) if(out[i]!=2.0f*x[i]+y[i]) ++wrong;
  std::printf("saxpy n=%d threads=256 wrong=%d ms=%.6f GB/s=%.2f GFLOP/s=%.2f\n",n,wrong,ms,3.0*bytes/(ms*1e6),2.0*n/(ms*1e6));
  CHECK(cudaFree(x)); CHECK(cudaFree(y)); CHECK(cudaFree(out)); return wrong?1:0;
}
