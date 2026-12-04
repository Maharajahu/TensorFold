#pragma once
namespace day_relative {
using Pair=unsigned long long;
__device__ __forceinline__ Pair pair(float a,float b){
    return (Pair(__float_as_uint(b))<<32)|__float_as_uint(a);
}
__device__ __forceinline__ Pair madd(Pair a,Pair b,Pair v){
    Pair out;
    asm("fma.rn.f32x2 %0,%1,%2,%3;":"=l"(out):"l"(a),"l"(b),"l"(v));
    return out;
}
__device__ __forceinline__ float lo(Pair v){return __uint_as_float(unsigned(v));}
__device__ __forceinline__ float hi(Pair v){return __uint_as_float(unsigned(v>>32));}

template<int rows,int cols,int threads,int feeder,bool simd>
__global__ void table(const uint16_t* __restrict__ x,const uint16_t* __restrict__ w,
                      uint16_t* __restrict__ y,int total){
    static_assert(cols%(threads*2)==0 && 1024%cols==0);
    constexpr int pairs=cols/threads/2;
    const int first=blockIdx.x*rows;
    const int edge=blockIdx.y*cols;
    const int lane=threadIdx.x%32;
    Pair acc[rows][pairs]={};
    __shared__ float queries[feeder==2?rows*16:1];
    if constexpr(feeder==2){
        for(int t=threadIdx.x;t<rows*16;t+=threads)
            queries[t]=ink2::bf(x[(size_t(first)+t/16)*16+t%16]);
        __syncthreads();
    }
    float local[rows];
    if constexpr(feeder==1){
        #pragma unroll
        for(int r=0;r<rows;++r)local[r]=ink2::bf(x[size_t(first+r)*16+(lane&15)]);
    }
    #pragma unroll
    for(int k=0;k<16;++k){
        Pair weight[pairs];
        #pragma unroll
        for(int j=0;j<pairs;++j){
            const int d=edge+2*(threads*j+threadIdx.x);
            unsigned taps=*reinterpret_cast<const unsigned*>(w+size_t(k)*1024+d);
            weight[j]=pair(__uint_as_float(taps<<16),__uint_as_float(taps&0xffff0000));
        }
        #pragma unroll
        for(int r=0;r<rows;++r){
            float a;
            if constexpr(feeder==1)a=__shfl_sync(0xffffffff,local[r],k);
            else if constexpr(feeder==2)a=queries[r*16+k];
            else a=ink2::bf(x[size_t(first+r)*16+k]);
            #pragma unroll
            for(int j=0;j<pairs;++j){
                if constexpr(simd)acc[r][j]=madd(pair(a,a),weight[j],acc[r][j]);
                else acc[r][j]=pair(fmaf(a,lo(weight[j]),lo(acc[r][j])),fmaf(a,hi(weight[j]),hi(acc[r][j])));
            }
        }
    }
    #pragma unroll
    for(int r=0;r<rows;++r){
        #pragma unroll
        for(int j=0;j<pairs;++j){
            size_t col=edge+2*(threads*j+threadIdx.x);
            auto v=acc[r][j];
            *reinterpret_cast<unsigned*>(y+size_t(first+r)*1024+col)=ink2::pack_rn(lo(v),hi(v));
        }
    }
}
}
