// Lossless read cache for frozen, aligned rows of BF16. The canonical dense
// tensor is retained for training, prefill and any unrepresentable vector.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace p24 {
using u32 = unsigned;
using bf = __nv_bfloat16;

// For each pair save the sign, all mantissa bits, and the exponent offset.
// The fourth pair's two 12-bit codes occupy the three spare nibble pairs.
constexpr u32 OFFSET = 0x36003600u; // biased exponent 108
constexpr u32 LO = 0x07ff07ffu, S = 0x80008000u, NIB = 0x78007800u;
constexpr u32 ESC = 0xffffffffu;
__device__ __forceinline__ u32 encode(u32 z, u32& invalid) {
    const u32 d = (z & ~S) - OFFSET;
    invalid |= d & ~LO;
    return (z & S) | (d & LO);
}
__device__ __forceinline__ uint3 pack(uint4 w) {
    u32 invalid = 0;
    u32 a=encode(w.x, invalid), b=encode(w.y, invalid);
    u32 c=encode(w.z, invalid), d=encode(w.w, invalid);
    d=(d&LO)|((d&S)>>4);
    a |= (d<<11)&NIB;
    b |= (d<<7)&NIB;
    c |= (d<<3)&NIB;
    // The sentinel is also legal data. In either case use the source vector.
    return make_uint3(invalid ? ESC : a, b, c);
}
__device__ __forceinline__ uint4 decode(uint3 v) {
    u32 d=((v.x&NIB)>>11)|((v.y&NIB)>>7)|((v.z&NIB)>>3);
    return make_uint4((v.x&~NIB)+OFFSET,(v.y&~NIB)+OFFSET,
                      (v.z&~NIB)+OFFSET,((d&LO)+OFFSET)|((d<<4)&S));
}
__device__ __forceinline__ void store(u32* __restrict__ p, int i, uint3 v) {
    // A warp reads two contiguous 128 B lines, then a third line.
    u32* q=p+(i>>5)*96;
    reinterpret_cast<uint2*>(q)[i&31]=make_uint2(v.x,v.y);
    q[64+(i&31)]=v.z;
}
// Logical vector i contains eight operands of one lane in the reduction.
// Consecutive lanes read consecutive columns in each 32-column strip.
__device__ __forceinline__ uint4 gather(const uint4* w,int i) {
    const unsigned short* t=reinterpret_cast<const unsigned short*>(w)+(i>>5)*256+(i&31);
    return make_uint4(t[0]|(u32(t[32])<<16),t[64]|(u32(t[96])<<16),
                      t[128]|(u32(t[160])<<16),t[192]|(u32(t[224])<<16));
}
__device__ __forceinline__ uint4 fetch(const uint4* __restrict__ w,
        const u32* __restrict__ p,int i) {
    const u32* q=p+(i>>5)*96;
    const uint2 ab=reinterpret_cast<const uint2*>(q)[i&31];
    const u32 c=q[64+(i&31)];
    if (ab.x==ESC) return gather(w,i);
    return decode(make_uint3(ab.x,ab.y,c));
}
__global__ void compress(const uint4* __restrict__ w,u32* __restrict__ p,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) store(p,i,pack(gather(w,i)));
}
__global__ void audit(const uint4* __restrict__ w,const u32* __restrict__ p,int n,int* stats) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto a=gather(w,i), b=fetch(w,p,i);
    if (a.x!=b.x||a.y!=b.y||a.z!=b.z||a.w!=b.w) atomicAdd(stats,1);
    if (p[(i>>5)*96+2*(i&31)]==ESC) atomicAdd(stats+1,1);
}
} // namespace p24
extern "C" int pack_bf(const uint4* w,unsigned* p,int n,int* stats,cudaStream_t s) {
    if(n<=0||n%32) return cudaErrorInvalidValue;
    p24::compress<<<(n+255)/256,256,0,s>>>(w,p,n);
    if(stats) p24::audit<<<(n+255)/256,256,0,s>>>(w,p,n,stats);
    return cudaGetLastError();
}
