// Prepack the original FP4 bytes into the order consumed by BF16 MMA.
namespace packed_experts {
extern "C" __global__ void tf_ink2_pack_frag(const uint8_t* codes,const uint8_t* scales,
                           uint32_t* dst,uint16_t* scale_dst,int N,int K,int E) {
    size_t t=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(t>=size_t(E)*N*K/8)return;
    int lane=t%32, kg=(t/32)%(K/32);
    size_t block=t/(32*(K/32));
    size_t row=block*8+lane/4;
    const auto* c=codes+(row*K)/2+kg*16+2*(lane%4);
    dst[t]=*reinterpret_cast<const uint16_t*>(c)|(uint32_t(*reinterpret_cast<const uint16_t*>(c+8))<<16);
    if((lane&3)==0)scale_dst[t/4]=*reinterpret_cast<const uint16_t*>(scales+row*(K/16)+kg*2);
}
extern "C" __global__ void tf_ink2_frag_lut(const float* amax,const float* den,uint16_t* memory,int E){
    int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=E*256)return;
    const float outer=__fdiv_rn(ink2o::bf(amax[i>>8]),ink2o::bf(den[0]));
    const float scale=ink2o::e4m3(i&255);
    uint32_t bytes[4]={};
    for(unsigned mag=0;mag<8;mag++){
        const uint16_t b=__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(ink2o::e2m1(mag),scale),outer)));
        const unsigned shift=8*(mag%4);
        bytes[mag/4]|=uint32_t(b&255)<<shift;
        bytes[2+mag/4]|=uint32_t(b>>8)<<shift;
    }
    reinterpret_cast<uint4*>(memory)[i]=make_uint4(bytes[0],bytes[1],bytes[2],bytes[3]);
}
__device__ __forceinline__ uint32_t lookup_pair(uint4 t,uint32_t c){
    unsigned sel=c&0x77;
    unsigned lo=__byte_perm(t.x,t.y,sel),hi=__byte_perm(t.z,t.w,sel);
    const uint32_t pair=__byte_perm(lo,hi,0x5140);
    const uint32_t signs=((c&8)<<12)^((c&128)<<24);
    const uint32_t mask=((pair&0x7fffu)>0x7f80u?0u:0x8000u) |
                        (((pair>>16)&0x7fffu)>0x7f80u?0u:0x80000000u);
    return pair^(signs&mask);
}
template<bool Gate,int row_tiles=1>
__device__ __forceinline__ void exact_warp(const __nv_bfloat16* x, const uint32_t* codes,const uint16_t* scales,
                            const uint16_t* lut,const int* items,const int* nitems,const int* members,
                            __nv_bfloat16* y,int N,int K,int xstride,int slots,float gc,float uc) {
    const int lane=threadIdx.x&31, group=lane>>2, sub=lane&3;
    const int tile=blockIdx.x*(blockDim.x/32)+(threadIdx.x>>5);
    const int item=tile/(N/8),col=tile%(N/8);
    if(item>=*nitems)return;
    int e=items[item*3], first=items[item*3+1], n=items[item*3+2];
    bool valid[row_tiles][2];
    int member[row_tiles][2];
    const __nv_bfloat16* input[row_tiles][2];
    #pragma unroll
    for (int rt=0;rt<row_tiles;rt++) {
        #pragma unroll
        for(int h=0;h<2;h++){
            int idx=16*rt+group+8*h;
            valid[rt][h]=idx<n;
            member[rt][h]=idx<n?members[first+idx]:0;
            int pos=member[rt][h];
            input[rt][h]=x+size_t(Gate?pos/slots:pos)*xstride+4*sub;
        }
    }
    const int kg=K/32;
    const size_t b=(size_t(e)*(N/8)+col)*kg;
    const uint4* tables=reinterpret_cast<const uint4*>(lut)+size_t(e)*256;
    float sums[row_tiles][4]={};
    for(int step=0;step<kg;step++){
        uint32_t code=__ldg(codes+(b+step)*32+lane);
        uint16_t sc=__ldg(scales+(b+step)*8+group);
        const uint4 lo=__ldg(tables+(sc&255)),hi=__ldg(tables+(sc>>8));
        const uint32_t f0=lookup_pair(lo,code),f1=lookup_pair(lo,code>>8);
        const uint32_t f2=lookup_pair(hi,code>>16),f3=lookup_pair(hi,code>>24);
        #pragma unroll
        for(int rt=0;rt<row_tiles;rt++){
        const auto* xa=input[rt][0];const auto* xb=input[rt][1];
        uint2 a0=__ldg(reinterpret_cast<const uint2*>(xa+step*32)),b0=__ldg(reinterpret_cast<const uint2*>(xb+step*32));
        uint2 a1=__ldg(reinterpret_cast<const uint2*>(xa+step*32+16)),b1=__ldg(reinterpret_cast<const uint2*>(xb+step*32+16));
        mma(sums[rt],a0.x,b0.x,a0.y,b0.y,f0,f1);
        mma(sums[rt],a1.x,b1.x,a1.y,b1.y,f2,f3);
        }
    }
    #pragma unroll
    for(int rt=0;rt<row_tiles;rt++) {
    #pragma unroll
    for(int h=0;h<2;h++){
        if(!valid[rt][h])continue;
        const int mr=member[rt][h];
        const auto xy=__floats2bfloat162_rn(sums[rt][2*h],sums[rt][2*h+1]);
        if constexpr(Gate){
            const float raw=__bfloat162float(xy.x);
            const float g=gc*tanhf(raw/gc), u=uc*tanhf(__bfloat162float(xy.y)/uc);
            const float sigmoid=1.f/(1.f+expf(-raw));
            y[size_t(mr)*(N/2)+col*4+sub]=__float2bfloat16_rn(g*sigmoid*u);
        }else{
            *reinterpret_cast<__nv_bfloat162*>(y+size_t(mr)*N+col*8+2*sub)=xy;
        }
    }}
}
} // namespace packed_experts

#define INK2_FRAGMENT_KERNEL(name, gate, batch) \
extern "C" __global__ void __launch_bounds__(128) name(const __nv_bfloat16* x,const uint32_t* codes, \
        const uint16_t* scales, const uint16_t* lut,const int* items,const int* count,const int* members, \
        __nv_bfloat16* out,int n,int k,int stride,int slots,float gc,float uc) { \
    packed_experts::exact_warp<gate,batch>(x,codes,scales,lut,items,count,members,out,n,k,stride,slots,gc,uc); \
}
INK2_FRAGMENT_KERNEL(tf_ink2_frag_gate_16,true,1)
INK2_FRAGMENT_KERNEL(tf_ink2_frag_gate_64,true,4)
INK2_FRAGMENT_KERNEL(tf_ink2_frag_down_16,false,1)
INK2_FRAGMENT_KERNEL(tf_ink2_frag_down_64,false,4)
#undef INK2_FRAGMENT_KERNEL
