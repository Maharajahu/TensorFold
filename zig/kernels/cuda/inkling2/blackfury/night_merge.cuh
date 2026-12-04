// Each warp group folds one independent chunk. The final reducer consumes them in original order.
template<int warps_per_chunk>
__global__ void chunk_merge(const float* __restrict__ parts,const float2* __restrict__ states,
        const uint16_t* sink,const uint16_t* gate,const int* positions,uint16_t* out,int heads) {
    using namespace ink2;
    constexpr int lanes=32*warps_per_chunk, per_lane=kDim/lanes;
    __shared__ float outputs[8][kDim];
    __shared__ float2 summary[8];
    const int rh=blockIdx.x,c=threadIdx.x/lanes, d=threadIdx.x%lanes;
    const int pos=positions[rh/heads];
    float M=-INFINITY,L=0.f,O[per_lane]={};
    const int last=pos<c*16384 ? -1 : min(15,(pos-c*16384)/1024);
    for(int u=0;u<=last;++u){
        const size_t at=size_t(rh)*128+c*16+u;
        const float2 sm=states[at];
        float a,b;
        fold(M,L,sm.x,sm.y,a,b);
        #pragma unroll
        for(int j=0;j<per_lane;++j) O[j]=scaled(O[j],a,parts[at*kDim+d+j*lanes],b);
    }
    if(d==0)summary[c]=make_float2(M,L);
    #pragma unroll
    for(int j=0;j<per_lane;++j) outputs[c][d+j*lanes]=O[j];
    __syncthreads();
    const int col=threadIdx.x;
    if(col>=kDim)return;
    float mm=-INFINITY,ll=0.f,o=0.f;
    #pragma unroll
    for(int i=0;i<8;++i){
        const float2 ml=summary[i];
        const float mn=fmaxf(mm,ml.x);
        const float a=exp2f(mm-mn),b=exp2f(ml.x-mn);
        ll=ll*a+ml.y*b;
        o=o*a+outputs[i][col]*b;mm=mn;
    }
    const float sk=bf(sink[rh])*kLog2e;
    const float mf=fmaxf(mm,sk),a=exp2f(mm-mf);
    const float y=o*a/(ll*a+exp2f(sk-mf));
    const float gv=bf(gate[size_t(rh)*kDim+col]);
    out[size_t(rh)*kDim+col]=tobf(y*(1.0f/(1.0f+expf(-gv))));
}
