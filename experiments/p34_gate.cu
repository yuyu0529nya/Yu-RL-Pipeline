// Decode with MMA's 16-row operand assigned to requests, 8 columns to
// outputs. Reuse the P2-5 packed layout and its exception path exactly.
#include "p25_mma.cu"

namespace p34 {
using namespace p25;
template<int W, int U>
__global__ void transpose16(const u32* __restrict__ x, const u32* __restrict__ w,
                            const u32* __restrict__ p, bf* __restrict__ y) {
    constexpr int K=3584, N=37888;
    int id=blockIdx.x*W+(threadIdx.x>>5);
    int r=(threadIdx.x&31)>>2, t=threadIdx.x&3;
    int row=id*8+r;
    const u32* base=p+id*(K/32)*96;
    float4 c={};
    #pragma unroll U
    for(int j=0;j<K/32;j++) {
        uint4 b=tile<K>(w,base+j*96,row,j);
        uint4 l=read4(x+r*(K/2)+j*16+t);
        uint4 h=read4(x+(r+8)*(K/2)+j*16+t);
        mma(c,l.x,h.x,l.y,h.y,b.x,b.y);
        mma(c,l.z,h.z,l.w,h.w,b.z,b.w);
    }
    bf *out=y+r*N+id*8+2*t;
    out[0]=__float2bfloat16_rn(c.x);
    out[1]=__float2bfloat16_rn(c.y);
    out[8*N]=__float2bfloat16_rn(c.z);
    out[8*N+1]=__float2bfloat16_rn(c.w);
}
}

extern "C" int gate16(const unsigned* x,const unsigned* w,const unsigned* p,p24::bf* y,
                      int mode,cudaStream_t s) {
    using namespace p34;
    switch(mode) {
        case 1: transpose16<2,2><<<37888/16,64,0,s>>>(x,w,p,y); break;
        case 2: transpose16<4,2><<<37888/32,128,0,s>>>(x,w,p,y); break;
        case 3: transpose16<4,4><<<37888/32,128,0,s>>>(x,w,p,y); break;
        case 4: transpose16<8,2><<<37888/64,256,0,s>>>(x,w,p,y); break;
        case 5: transpose16<8,4><<<37888/64,256,0,s>>>(x,w,p,y); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
