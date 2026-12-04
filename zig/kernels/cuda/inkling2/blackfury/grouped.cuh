#pragma once
namespace tf_inkling_mini {
// Only used on a local verifier visit whose Q/K/V controllers share input x.
// normed bank lanes have physical pitch 7; GEMM projections are issued at 8.
__global__ void cg_prepare(const float* x,const Bf* normed,Bf* out,int bank_pitch,int projection_pitch) {
    __shared__ float sh[8]; const int row=blockIdx.x, source=row*width, t=threadIdx.x;
    float vals[width/256], sum=0.0f;
    #pragma unroll
    for(int i=0;i<width/256;i++){ const float v=x[source+t+256*i];vals[i]=v; sum+=v*v; }
    const float sc=rsqrtf(block_sum(sum,sh)/width+1e-6f);
    #pragma unroll
    for(int kind=0;kind<3;kind++){
        Bf* dst=out+(kind*projection_pitch+row)*2*width;const Bf* b=normed+(kind*bank_pitch+row)*width;
        #pragma unroll
        for(int i=0;i<width/256;i++){const int c=t+256*i;dst[c]=bf(vals[i]*sc); dst[width+c]=b[c];}
    }
}
__global__ void cg_apply(const float* x,const float* msg,const float* joined,float* y,int bank_pitch,int pitch,int n){
    const int kind=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const float* g=joined+kind*pitch*2*width;const int j=i+(i/width)*width;
    const float f=g[j+width]; y[kind*pitch*width+i]=(1.0f-tanhf(f))*x[i]+tanhf(g[j])*msg[kind*bank_pitch*width+i];
}
struct CgScale { const Bf* d[3]; }; struct CgOut { Bf* d[3]; };
__global__ void cg_rms(const float* x,CgScale norm,CgOut dst,int pitch){
    __shared__ float partial[8];const int kind=blockIdx.y;
    x+=(kind*pitch+blockIdx.x)*width; Bf* y=dst.d[kind]+blockIdx.x*width;const Bf* gamma=norm.d[kind];
    float sum=0.0f; for (int c=threadIdx.x;c<width;c+=blockDim.x) sum+=x[c]*x[c];
    const float s=rsqrtf(block_sum(sum,partial)/width+1e-6f);
    for(int c=threadIdx.x;c<width;c+=blockDim.x) y[c]=bf(x[c]*s*(gamma?value(gamma[c]):1.0f));
}
}
