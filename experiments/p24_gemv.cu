#include "p24_bf16.cuh"

namespace p24 {
__device__ __forceinline__ float low(u32 u) { return __uint_as_float(u<<16); }
__device__ __forceinline__ float high(u32 u) { return __uint_as_float(u&0xffff0000u); }
__device__ __forceinline__ float dot_pair(float s,u32 a,u32 b) {
    return __fmaf_rn(high(a),high(b),__fmaf_rn(low(a),low(b),s));
}
__device__ __forceinline__ float dot8(float s,uint4 a,uint4 b) {
    s=dot_pair(s,a.x,b.x);
    s=dot_pair(s,a.y,b.y);
    s=dot_pair(s,a.z,b.z);
    return dot_pair(s,a.w,b.w);
}

// Reorder a single input once instead of extracting eight scalars per row.
__global__ void reorder(const uint4* x,uint4* buf,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) buf[i]=gather(x,i);
}

template<int K, int WARPS, int UNROLL, int PATH>
__global__ void gemv32(const uint4* __restrict__ x,const uint4* __restrict__ w,
                       const u32* __restrict__ cache,bf* __restrict__ y) {
    const int lane=threadIdx.x&31;
    const int row=blockIdx.x*WARPS+(threadIdx.x>>5);
    float acc=0.f;
    // FP32 chain by increasing column within a lane, then 16,8,4,2,1.
    #pragma unroll UNROLL
    for (int j=0;j<K/256;j++) {
        const int i=j*32+lane;
        const int wi=row*(K/8)+i;
        const uint4 b=PATH==0?gather(w,wi):fetch(w,cache,wi);
        acc=dot8(acc,b,PATH>1 ? x[i] : gather(x,i));
    }
    #pragma unroll
    for(int delta=16;delta>0;delta>>=1)
        acc=__fadd_rn(acc,__shfl_down_sync(0xffffffffu,acc,delta));
    if(lane==0) y[row]=__float2bfloat16_rn(acc);
}

template<int K>
int launch(const uint4* x,const uint4* w,const u32* cache,bf* y,int rows,int mode,cudaStream_t s) {
#define CASE(M,W,U,P) case M: gemv32<K,W,U,P><<<rows/(W),32*(W),0,s>>>(x,w,cache,y); break
    switch(mode) {
        CASE(0,4,2,0);
        CASE(1,4,1,1);
        CASE(2,4,2,1);
        CASE(3,4,4,1);
        CASE(4,2,2,1);
        CASE(5,8,2,1);
        CASE(6,4,1,2);
        CASE(7,4,2,2);
        CASE(8,4,4,2);
        CASE(9,2,2,2);
        CASE(10,8,2,2);
        CASE(11,4,7,2);
        default: return cudaErrorInvalidValue;
    }
#undef CASE
    return cudaGetLastError();
}
} // namespace p24

extern "C" int gemv_bf(const uint4* x,const uint4* w,const unsigned* cache,p24::bf* y,
                        int n,int k,int mode,uint4* buf,cudaStream_t s) {
    if (mode>=6) {
        if(!buf) return cudaErrorInvalidValue;
        p24::reorder<<<(k/8+127)/128,128,0,s>>>(x,buf,k/8);
        x=buf;
    }
    if(n==37888&&k==3584) return p24::launch<3584>(x,w,cache,y,n,mode,s);
    if(n==3584&&k==18944) return p24::launch<18944>(x,w,cache,y,n,mode,s);
    return cudaErrorInvalidValue;
}
