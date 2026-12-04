#pragma once
namespace target_head_guard {
constexpr int K=width,N=padded_vocab,liveV=vocab,issued=inkling_d2::block;
struct Norm { float full,residual,reconstructed; };
constexpr float round_guard=0.0011f; // Empirical conservative envelope; not an ISA guarantee.
constexpr int tile_size=1024, tiles=(liveV+tile_size-1)/tile_size, max_list=128;

template<bool packed>
__global__ void measure_norms(const __nv_bfloat16* bf,const signed char* q,const float* s,Norm* out){
    const int r=blockIdx.x,t=threadIdx.x;
    __shared__ double v[3][128];
    double a=0,b=0,c=0;
    for(int j=t;j<K;j+=128){
        const size_t i=size_t(r)*K+j;size_t code=i;
        if constexpr(packed){
            const int word=j/4, lane=(r%8)*4+word%4;
            const size_t packed_word=(((size_t(r/16)*(K/32)+word/8)*32+lane)*4)+(word%8/4)*2+(r%16/8);
            code=packed_word*4+j%4;
        }
        const double x=__bfloat162float(bf[i]),y=double(q[code])*s[r];
        a+=x*x;b+=(x-y)*(x-y);c+=y*y;
    }
    v[0][t]=a;v[1][t]=b;v[2][t]=c;__syncthreads();
    for(int k=64;k;k/=2){if(t<k)for(int j=0;j<3;++j)v[j][t]+=v[j][t+k];__syncthreads();}
    if(!t)out[r]={__double2float_ru(sqrt(v[0][0])),__double2float_ru(sqrt(v[1][0])),__double2float_ru(sqrt(v[2][0]))};
}
__device__ __forceinline__ float radius(Norm x,Norm w){
    return (x.full*w.residual+x.residual*w.reconstructed+round_guard*x.full*w.full)*1.00001f+1e-12f;
}
__global__ void form_bounds(const int* integers,const float* sx,const float* sw,const Norm* nx,const Norm* nw,
                             float* uppers,float* lowers){
    const int t=threadIdx.x,r=blockIdx.y,base=blockIdx.x*tile_size;const Norm x=nx[r];
    __shared__ float temp[128];float best=-INFINITY;
    for(int j=t;j<tile_size && base+j<liveV;j+=128){const int id=base+j;const Norm w=nw[id];
        const float raw=float(integers[size_t(r)*N+id])*sx[r]*sw[id];
        const float err=radius(x,w);
        const float lo=raw-err,hi=raw+err;
        uppers[size_t(r)*liveV+id]=isfinite(hi)?nextafterf(hi,INFINITY):INFINITY;
        if(isfinite(lo))best=fmaxf(best,nextafterf(lo,-INFINITY));
    }
    temp[t]=best;__syncthreads();for(int k=64;k;k/=2){if(t<k)temp[t]=fmaxf(temp[t],temp[t+k]);__syncthreads();}
    if(!t)lowers[r*tiles+blockIdx.x]=temp[0];
}
__global__ void compact_bounds(const float* upper,const float* lower,int* count,int* ids){
    const int r=blockIdx.y,t=threadIdx.x;__shared__ float m[256];
    m[t]=t<tiles?lower[r*tiles+t]:-INFINITY;__syncthreads();
    for(int k=128;k;k/=2){if(t<k)m[t]=fmaxf(m[t],m[t+k]);__syncthreads();}
    const int base=blockIdx.x*tile_size;
    for(int j=t;j<tile_size && base+j<liveV;j+=256){int id=base+j;
        if(upper[size_t(r)*liveV+id]>=m[0]){int p=atomicAdd(count+r,1);if(p<max_list)ids[r*max_list+p]=id;}
    }
}
__global__ void rescore_list(const __nv_bfloat16* weights,const __nv_bfloat16* inputs,const int* counts,
                             const int* ids,double2* exact){
    const int r=blockIdx.y,i=blockIdx.x,t=threadIdx.x;
    if(counts[r]<2 || counts[r]>max_list || i>=counts[r])return;
    const int col=ids[r*max_list+i];double sum=0,abs_sum=0;
    for(int j=t;j<K;j+=128){double a=__bfloat162float(inputs[r*K+j]),b=__bfloat162float(weights[size_t(col)*K+j]);sum+=a*b;abs_sum+=fabs(a*b);}
    __shared__ double2 temp[128];temp[t]=make_double2(sum,abs_sum);__syncthreads();
    for(int k=64;k;k/=2){if(t<k){temp[t].x+=temp[t+k].x;temp[t].y+=temp[t+k].y;}__syncthreads();}
    if(!t){const double error=temp[0].y*round_guard+1e-12;exact[r*max_list+i]=make_double2(temp[0].x-error,temp[0].x+error);}
}
__global__ void decide_ids(const int* counts,const int* ids,const double2* bounds,int* output){
    const int r=blockIdx.x;if(threadIdx.x!=0)return;
    const int n=counts[r];int chosen=-1;
    if(n==1)chosen=ids[r*max_list];
    else if(n>1 && n<=max_list){
        int best=0;for(int i=1;i<n;++i)if(bounds[r*max_list+i].x>bounds[r*max_list+best].x)best=i;
        double other=-INFINITY;for(int i=0;i<n;++i)if(i!=best)other=fmax(other,bounds[r*max_list+i].y);
        if(bounds[r*max_list+best].x>other)chosen=ids[r*max_list+best];
    }
    output[r]=chosen;
}
__global__ void check_envelope(const int* dots,const float* reference,const float* sx,const float* sw,
        const Norm* x,const Norm* w,unsigned* stats){
    int r=blockIdx.y,c=blockIdx.x*blockDim.x+threadIdx.x;
    bool outside=false;
    if(c<liveV){
        const size_t i=size_t(r)*N+c;
        float raw=float(dots[i])*sx[r]*sw[c],err=radius(x[r],w[c]),ref=reference[i];
        outside=!isfinite(raw)||!isfinite(ref)||!(fabsf(raw-ref)<=err);
    }
    const unsigned bad=__ballot_sync(0xffffffffu,outside);
    if(!(threadIdx.x%32) && bad)atomicAdd(stats,__popc(bad));
    if(c==0)atomicAdd(stats+1,liveV);
}
__global__ void check_choices(const int* selected,const Pick* ref,int n,unsigned* stats){
    int r=threadIdx.x;if(r>=n)return;
    int id=selected[r];
    if(id<0)atomicAdd(stats+2,1);
    else{
        atomicAdd(stats+3,unsigned(id!=ref[r].token));
        atomicAdd(stats+4,unsigned((id^1)!=ref[r].token));
    }
}
__device__ __forceinline__ bool safe_norm(Norm v){
    return isfinite(v.full) && isfinite(v.reconstructed) && isfinite(v.residual)
        && v.full < 1e8f && v.reconstructed < 1e8f && v.residual < 1e8f;
}
__global__ void validate_head_weights(const Norm* norms,unsigned* bad){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<liveV && !safe_norm(norms[i]))atomicExch(bad,1u);
}
constexpr int needs_dense = 2;
__global__ void selected_picks(const int* selected,const Norm* inputs,Pick* picks,int rows,bool force_dense){
    int r=threadIdx.x;
    if(r<rows){
        int id=selected[r];
        picks[r]=(!force_dense && id>=0 && safe_norm(inputs[r]))? Pick{0.0f,id,0}:Pick{0.0f,0,needs_dense};
    }
}
struct Buffers{
    inkling_d2::IntProjection packed{};
    bool safe_weights=false;
    Norm *weights=nullptr,*inputs=nullptr;
    int *raw=nullptr,*counts=nullptr,*ids=nullptr,*selected=nullptr;
    float *upper=nullptr,*lower=nullptr;
    double2* scores=nullptr;unsigned* stats=nullptr;
    template<class Pool>void init(Pool& pool,DFlash2& d2,const Bf* unembed,cudaStream_t stream){
        for(const auto& p:d2.int_plans)if(p.canonical==unembed && p.n==N && p.k==K)packed=p;
        if(!packed.codes)throw std::runtime_error("No resident full-vocabulary D2 head for target screening");
        weights=pool.template make<Norm>(N);inputs=pool.template make<Norm>(issued);raw=pool.template make<int>(issued*N);
        upper=pool.template make<float>(issued*liveV);lower=pool.template make<float>(issued*tiles);
        counts=pool.template make<int>(issued);ids=pool.template make<int>(issued*max_list);selected=pool.template make<int>(issued);
        scores=pool.template make<double2>(issued*max_list);stats=pool.template make<unsigned>(5);
        measure_norms<true><<<N,128,0,stream>>>(unembed,reinterpret_cast<const signed char*>(packed.codes),packed.scale,weights);
        CUDA(cudaMemsetAsync(stats,0,sizeof(unsigned),stream));
        validate_head_weights<<<(liveV+255)/256,256,0,stream>>>(weights,stats);
        unsigned bad=0;
        CUDA(cudaMemcpyAsync(&bad,stats,sizeof(bad),cudaMemcpyDeviceToHost,stream));
        CUDA(cudaStreamSynchronize(stream));
        safe_weights=(bad==0);
        CUDA(cudaGetLastError());
    }
    void select(DFlash2& d2,const Bf* w,const Bf* x,int rows,cudaStream_t stream){
        inkling_d2::quant_int8<false><<<rows,128,0,stream>>>(x,d2.int_x,d2.int_scales,K);
        inkling_d2::project_int8<int><<<(N+63)/64,128,0,stream>>>(packed,d2.int_x,d2.int_scales,raw,rows,N);
        measure_norms<false><<<rows,128,0,stream>>>(x,reinterpret_cast<signed char*>(d2.int_x),d2.int_scales,inputs);
        form_bounds<<<dim3(tiles,rows),128,0,stream>>>(raw,d2.int_scales,packed.scale,inputs,weights,upper,lower);
        CUDA(cudaMemsetAsync(counts,0,rows*sizeof(int),stream));
        compact_bounds<<<dim3(tiles,rows),256,0,stream>>>(upper,lower,counts,ids);
        rescore_list<<<dim3(max_list,rows),128,0,stream>>>(w,x,counts,ids,scores);
        decide_ids<<<rows,1,0,stream>>>(counts,ids,scores,selected);
    }
    void audit(DFlash2& d2,const float* logits,const Pick* chosen,int rows,cudaStream_t stream){
        CUDA(cudaMemsetAsync(stats,0,5*sizeof(unsigned),stream));
        check_envelope<<<dim3((liveV+255)/256,rows),256,0,stream>>>(raw,logits,d2.int_scales,packed.scale,inputs,weights,stats);
        check_choices<<<1,32,0,stream>>>(selected,chosen,rows,stats);
    }
};

} // namespace target_head_guard
