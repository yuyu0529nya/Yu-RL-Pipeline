// One lossless cache serves both the P2-4 scalar path and m16n8k16 MMA.
// Tiles of eight rows and 32 columns. Four lanes per row, four BF16 pairs
// per lane. Never replace the canonical matrix used for prefill and training.
#include "p24_bf16.cuh"

namespace p25 {
using namespace p24;

__device__ __forceinline__ uint4 read4(const u32* t) {
    return make_uint4(t[0],t[4],t[8],t[12]);
}
template<int K>
__device__ __forceinline__ const u32* original(const u32* w,int i) {
    int tile=i>>5;
    int first=(tile/(K/32))*8;
    int offset=16*(tile%(K/32));
    return w+(first+((i>>2)&7))*(K/2)+offset+(i&3);
}
template<int K,bool CHECK>
__global__ void encode_tiles(const u32* __restrict__ w,u32* __restrict__ p,int* stats) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    uint4 v=read4(original<K>(w,i));
    if (!CHECK) { store(p,i,pack(v)); return; }
    const u32* q=p+(i>>5)*96;
    uint2 h=reinterpret_cast<const uint2*>(q)[i&31];
    if (h.x==ESC) atomicAdd(stats+1,1);
    uint4 r=h.x==ESC?v:decode(make_uint3(h.x,h.y,q[64+(i&31)]));
    if (v.x!=r.x||v.y!=r.y||v.z!=r.z||v.w!=r.w) atomicAdd(stats,1);
}
template<int K>
__device__ __forceinline__ uint4 tile(const u32* w,const u32* q,int row,int j) {
    int lane=threadIdx.x&31;
    const uint2 v=reinterpret_cast<const uint2*>(q)[lane];
    const u32 z=q[64+lane];
    if(v.x==ESC) return read4(w+row*(K/2)+j*16+(lane&3));
    return decode(make_uint3(v.x,v.y,z));
}
__device__ __forceinline__ float lo(u32 v){return __uint_as_float(v<<16);}
__device__ __forceinline__ float hi(u32 v){return __uint_as_float(v&0xffff0000u);}
__device__ __forceinline__ void add(float& a,float& b,u32 t,u32 x) {
    a=__fmaf_rn(lo(t),lo(x),a);
    b=__fmaf_rn(hi(t),hi(x),b);
}
__device__ __forceinline__ float halfsum(float a,float b,float c,float d) {
    float s=__fadd_rn(__fadd_rn(a,c),__fadd_rn(b,d));
    s=__fadd_rn(s,__shfl_xor_sync(0xffffffffu,s,2));
    return __fadd_rn(s,__shfl_xor_sync(0xffffffffu,s,1));
}

template<int K,int W,int U>
__global__ void one(const u32* __restrict__ x,const u32* __restrict__ w,
                    const u32* __restrict__ p,bf* __restrict__ y) {
    int id=blockIdx.x*W+(threadIdx.x>>5);
    int row=id*8+((threadIdx.x&31)>>2);
    int t=threadIdx.x&3;
    float a[8]={};
    const u32* base=p+id*(K/32)*96;
    #pragma unroll U
    for(int j=0;j<K/32;j++) {
        auto z=tile<K>(w,base+96*j,row,j);
        auto v=read4(x+j*16+t);
        add(a[0],a[1],z.x,v.x);
        add(a[2],a[3],z.y,v.y);
        add(a[4],a[5],z.z,v.z);
        add(a[6],a[7],z.w,v.w);
    }
    float s=halfsum(a[0],a[2],a[4],a[6])+halfsum(a[1],a[3],a[5],a[7]);
    if(t==0)y[row]=__float2bfloat16_rn(s);
}

__device__ __forceinline__ void mma(float4& c,u32 a0,u32 a1,u32 a2,u32 a3,u32 b0,u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w)
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
template<int K,int W,int U,int B>
__global__ void multi(const u32* __restrict__ x,const u32* __restrict__ w,
                      const u32* __restrict__ p,bf* __restrict__ y,int m,int n) {
    int id=blockIdx.x*W+(threadIdx.x>>5);
    int r=(threadIdx.x&31)>>2,t=threadIdx.x&3;
    int row=id*16+r;
    const u32* base=p+id*2*(K/32)*96;
    float4 c[B]={};
    #pragma unroll U
    for(int j=0;j<K/32;j++) {
        uint4 l=tile<K>(w,base+j*96,row,j);
        uint4 h=tile<K>(w,base+((K/32)+j)*96,row+8,j);
        #pragma unroll
        for(int b=0;b<B;b++) {
            int xi=r+8*b;
            auto v=read4(x+(xi<m?xi:0)*(K/2)+j*16+t);
            mma(c[b],l.x,h.x,l.y,h.y,v.x,v.y);
            mma(c[b],l.z,h.z,l.w,h.w,v.z,v.w);
        }
    }
    #pragma unroll
    for(int b=0;b<B;b++){
        int m0=b*8+2*t;
        if(m0<m) {
            y[m0*n+row]=__float2bfloat16_rn(c[b].x);
            y[m0*n+row+8]=__float2bfloat16_rn(c[b].z);
        }
        if(m0+1<m) {
            y[(m0+1)*n+row]=__float2bfloat16_rn(c[b].y);
            y[(m0+1)*n+row+8]=__float2bfloat16_rn(c[b].w);
        }
    }
}

template<int K,int W,int U>
void run(const u32* x,const u32* w,const u32* p,bf* y,int m,int n,cudaStream_t s) {
    if(m==1) one<K,W,U><<<n/(8*W),32*W,0,s>>>(x,w,p,y);
    else if(m<=8) multi<K,W,U,1><<<n/(16*W),32*W,0,s>>>(x,w,p,y,m,n);
    else multi<K,W,U,2><<<n/(16*W),32*W,0,s>>>(x,w,p,y,m,n);
}

template<int K>
int run_mode(const u32* x,const u32* w,const u32* p,bf* y,int m,int n,int mode,cudaStream_t s) {
    if(m<1||m>16||n%128) return cudaErrorInvalidValue;
    switch(mode){
        case 1:run<K,4,1>(x,w,p,y,m,n,s);break;
        case 2:run<K,4,2>(x,w,p,y,m,n,s);break;
        case 3:run<K,4,4>(x,w,p,y,m,n,s);break;
        case 4:run<K,2,2>(x,w,p,y,m,n,s);break;
        case 5:run<K,8,2>(x,w,p,y,m,n,s);break;
        default:return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
} // namespace p25

extern "C" int p25_pack(const unsigned* w,unsigned* p,int* stats,int n,int k,cudaStream_t s) {
    using namespace p25;
    if ((n!=37888||k!=3584)&&(n!=3584||k!=18944)) return cudaErrorInvalidValue;
    int blocks=n*k/(8*256);
    if(k==3584){
        encode_tiles<3584,false><<<blocks,256,0,s>>>(w,p,stats);
        encode_tiles<3584,true><<<blocks,256,0,s>>>(w,p,stats);
    }else{
        encode_tiles<18944,false><<<blocks,256,0,s>>>(w,p,stats);
        encode_tiles<18944,true><<<blocks,256,0,s>>>(w,p,stats);
    }
    return cudaGetLastError();
}
extern "C" int p25_mm(const unsigned* x,const unsigned* w,const unsigned* p,p24::bf* y,
                      int m,int n,int k,int mode,cudaStream_t s) {
    if(n==37888&&k==3584)return p25::run_mode<3584>(x,w,p,y,m,n,mode,s);
    if(n==3584&&k==18944)return p25::run_mode<18944>(x,w,p,y,m,n,mode,s);
    return cudaErrorInvalidValue;
}
