#include "common.cuh"
__global__ void add(const float* x, const float* y, float* out, int n) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i < n) out[i] = x[i] + y[i];
}
int main(int argc, char** argv) {
  int n = argc>1 ? argument(argv[1],1<<26) : 1<<24;
  int threads = argc>2 ? argument(argv[2],1024) : 256;
  bool copy = argc>3 && std::string(argv[3])=="--copy";
  if(argc>4 || (argc>3 && !copy)) return 2;
  size_t bytes = size_t(n)*sizeof(float); float *x,*y,*out;
  std::vector<float> hx(n),hy(n),ho(n);
  for(int i=0;i<n;++i) { hx[i]=(i%97)*0.25f; hy[i]=(i%19)*0.5f; }
  if(copy) {
    CHECK(cudaMalloc(&x,bytes)); CHECK(cudaMalloc(&y,bytes)); CHECK(cudaMalloc(&out,bytes));
    CHECK(cudaMemcpy(x,hx.data(),bytes,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(y,hy.data(),bytes,cudaMemcpyHostToDevice));
  } else {
    CHECK(cudaMallocManaged(&x,bytes)); CHECK(cudaMallocManaged(&y,bytes)); CHECK(cudaMallocManaged(&out,bytes));
    for(int i=0;i<n;++i) { x[i]=hx[i]; y[i]=hy[i]; }
  }
  int blocks = (n+threads-1)/threads;
  float ms=measure([&] { add<<<blocks,threads>>>(x,y,out,n); });
  CHECK(cudaDeviceSynchronize());
  if(copy) CHECK(cudaMemcpy(ho.data(),out,bytes,cudaMemcpyDeviceToHost));
  int wrong=0;
  for(int i=0;i<n;++i) if((copy?ho[i]:out[i]) != hx[i]+hy[i]) ++wrong;
  std::printf("vector_add mode=%s n=%d blocks=%d threads=%d wrong=%d ms=%.6f GB/s=%.2f GFLOP/s=%.2f\n",
    copy?"copy":"managed",n,blocks,threads,wrong,ms,3.0*bytes/(ms*1e6),n/(ms*1e6));
  CHECK(cudaFree(x)); CHECK(cudaFree(y)); CHECK(cudaFree(out));
  return wrong?1:0;
}
