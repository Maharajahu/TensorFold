#pragma once
#include "day_ingress_query.cuh"
namespace day_ingress {
struct Buffers {
    uint16_t *q,*rel,*small_k,*small_v,*large_k,*large_v;
    inkling_kv::Fp8 saved,active;
};
struct Sources {
    const uint16_t *q,*k,*v,*rel,*qs,*rs;
    const int* pos;
};
template<int warps,bool row_order,bool pair_codes>
__global__ void prepare(Sources in,Buffers out,int n,int heads,int kv_heads,int ring,int route,bool global,int first_q){
    int wi=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int nh=heads+2*kv_heads;
    if(wi>=n*nh)return;
    int row=row_order?wi/nh:wi%n;
    int y=row_order?wi%nh:wi/n;
    const int lane=threadIdx.x%32,pos=in.pos[row];
    if(y<heads){
        if(row>=first_q)query(in.q,in.rel,in.qs,in.rs,out.q,out.rel,heads,row,y,lane,pos,global);
        return;
    }
    const bool key=y<heads+kv_heads;int h=(y-heads)%kv_heads;
    const size_t src=(size_t(row)*kv_heads+h)*128+4*lane;
    uint2 bits=*reinterpret_cast<const uint2*>((key?in.k:in.v)+src);
    float x[4]={ink2::bf(uint16_t(bits.x)),ink2::bf(uint16_t(bits.x>>16)),ink2::bf(uint16_t(bits.y)),ink2::bf(uint16_t(bits.y>>16))};
    if(key)ink2::clip(x,22.627416997969522f);
    else{
        const float r=rsqrtf(ink2::warpSum(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]+x[3]*x[3])/128+1e-6f);
        for(int j=0;j<4;++j)x[j]*=r;
    }
    float peak=0.f;
    for(int j=0;j<4;++j){x[j]=ink2::bf(ink2::tobf(x[j]));peak=fmaxf(peak,fabsf(x[j]));}
    for(int d=16;d;d/=2)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
    float scale=peak>0.f?__fdiv_rn(peak,448.f):1.f;
    float inv=peak>0.f?__fdiv_rn(448.f,peak):1.f;
    if(scale<0x1p-126f){scale=0x1p-126f;inv=__fdiv_rn(1.f,scale);}
    unsigned codes=0;
    if constexpr(pair_codes){
        unsigned lo=__nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(x[0],inv),__fmul_rn(x[1],inv)),__NV_SATFINITE,__NV_E4M3);
        unsigned hi=__nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(x[2],inv),__fmul_rn(x[3],inv)),__NV_SATFINITE,__NV_E4M3);
        codes=lo|(hi<<16);
    }else{
        for(int j=0;j<4;++j)codes|=unsigned(__nv_cvt_float_to_fp8(__fmul_rn(x[j],inv),__NV_SATFINITE,__NV_E4M3))<<(8*j);
    }
    constexpr int short_ring=inkling_kv::short_ring;
    const size_t a=size_t(h)*ring+pos%ring,b=size_t(h)*short_ring+pos%short_ring;
    if(!lane)(key?out.active.ks:out.active.vs)[a]=scale;
    if(route!=2)reinterpret_cast<unsigned*>(key?out.active.k:out.active.v)[a*32+lane]=codes;
    if(route){
        uint2 mirror=make_uint2(inkling_kv::widen_pair(codes),inkling_kv::widen_pair(codes>>16));
        if(route==2)reinterpret_cast<uint2*>(key?out.large_k:out.large_v)[a*32+lane]=mirror;
        if(row+short_ring>=n){
            reinterpret_cast<uint2*>(key?out.small_k:out.small_v)[b*32+lane]=mirror;
            if(route==2){
                reinterpret_cast<unsigned*>(key?out.saved.k:out.saved.v)[b*32+lane]=codes;
                if(!lane)(key?out.saved.ks:out.saved.vs)[b]=scale;
            }
        }
    }
}
}
