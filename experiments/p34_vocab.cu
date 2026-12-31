// Reuse the frozen P2-5 layout. Only enable the output vocabulary projection.
// One exact pack check per eight values, including all exceptional vectors.
#include "p25_mma.cu"

extern "C" int vocab_pack(const unsigned *w, unsigned *p, int *stats, cudaStream_t s) {
    constexpr int blocks = 152064 * 3584 / (8 * 256);
    p25::encode_tiles<3584,false><<<blocks,256,0,s>>>(w,p,stats);
    p25::encode_tiles<3584,true><<<blocks,256,0,s>>>(w,p,stats);
    return cudaGetLastError();
}

extern "C" int vocab_matmul(const unsigned *x, const unsigned *w, const unsigned *p,
                             p24::bf *y, int m, int mode, cudaStream_t s) {
    return p25::run_mode<3584>(x,w,p,y,m,152064,mode,s);
}
