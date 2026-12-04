// Native prefill W13 on routed Inkling NVFP4 weights. The verifier and MXFP8 layers
// keep their original kernels. The bulk gather and activation use the same tile map.
extern "C" int inkling_grouped_nvfp4(const int*,int,int,int,int,const unsigned char*,const unsigned char*,const unsigned char*,const unsigned char*,void*,void*,size_t,cudaStream_t,int);
extern "C" int inkling_grouped_nvfp4_pp(const int*,int,int,int,int,const unsigned char*,const unsigned char*,const unsigned char*,const unsigned char*,void*,void*,size_t,cudaStream_t,int);
namespace w13 {
constexpr int tile=128, groups=width/16, packed_width=width/2;
constexpr size_t workspace_bytes=16u<<20;
__global__ void compare(const uint16_t* first,const uint16_t* second,size_t n,unsigned* counter,bool inject=false) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const unsigned mask=__ballot_sync(0xffffffffu,i<n && first[i]!=(second[i]^unsigned(inject && i==0)));
    if(mask && (threadIdx.x&31)==0) atomicAdd(counter,__popc(mask));
}

template<int k=width>
__device__ __forceinline__ int swizzled_scale(int row,int col) {
    return ((((row/128)*(k/64)+col/4)*32+row%32)*4+(row%128)/32)*4+col%4;
}

template<int k=width>
__global__ void swizzle_weights(const u8* source,u8* dest) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr int groups=k/16;
    if(i<experts*width*(groups/4)){
        const int row=i/(groups/4), q=i%(groups/4);
        reinterpret_cast<uint32_t*>(dest)[swizzled_scale<k>(row,q*4)/4]=
            reinterpret_cast<const uint32_t*>(source)[i];
    }
}

__global__ void plan(const int* counts,int threshold,int2* big,int2* small,int* totals) {
    __shared__ int big_counts[experts],small_counts[experts];
    const int e=threadIdx.x,n=counts[e],tiles=(n+tile-1)/tile;
    big_counts[e]=n>=threshold?tiles:0;
    small_counts[e]=n<threshold?tiles:0;
    __syncthreads();
    int b=0,s=0;
    for(int j=0;j<e;++j){b+=big_counts[j];s+=small_counts[j];}
    for(int k=0;k<big_counts[e];++k) big[b+k]=make_int2(e,k*tile);
    for(int k=0;k<small_counts[e];++k) small[s+k]=make_int2(e,k*tile);
    if(e==experts-1){totals[0]=b+big_counts[e];totals[1]=s+small_counts[e];}
}

template<int k=width>
__global__ void gather(const uint4* src,const u8* scales,const int* slots,const int* counts,int rows,
                       const int2* map,const int* totals,uint4* x,u8* sx) {
    const int r=blockIdx.x,block=r/tile;
    if(block>=totals[0]) return;
    const int2 ticket=map[block];
    const int local=ticket.y+r%tile,t=threadIdx.x;
    const bool live=local<counts[ticket.x];
    constexpr int packed_width=k/2,groups=k/16;
    const int row=live?slots[ticket.x*rows+local]/(k==width?top:1):0;
    if(t<packed_width/16) x[r*(packed_width/16)+t]=live?src[row*(packed_width/16)+t]:make_uint4(0,0,0,0);
    if(t<groups/4) reinterpret_cast<uint32_t*>(sx)[swizzled_scale<k>(r,t*4)/4]=
        live?reinterpret_cast<const uint32_t*>(scales)[row*(groups/4)+t]:0;
}

template<bool gate_up=true>
__global__ void finish(const Bf* y,const int2* map,const int* totals,const int* slots,const int* counts,
                       int rows,const float* maxima,const float* wmax,float inverse,const float* weights,Bf* out) {
    constexpr int cols=gate_up?mid:width;
    constexpr int blocks=(cols/4+127)/128;
    const int r=blockIdx.x/blocks, b=r/tile;
    if(b>=totals[0]) return;
    const int2 t=map[b];
    const int local=t.y+r%tile;
    if(local>=counts[t.x]) return;
    const int slot=slots[t.x*rows+local],c=4*(blockIdx.x%blocks*128+threadIdx.x);
    if(c>=cols) return;
    const float scale=(maxima[gate_up ? slot/top : slot]*wmax[t.x])*inverse;
    alignas(8) Bf results[4];
    if constexpr(gate_up) {
        alignas(16) Bf v[8];
        *reinterpret_cast<uint4*>(v)=*reinterpret_cast<const uint4*>(y+size_t(r)*width+2*c);
        #pragma unroll
        for(int j=0;j<4;++j)
            results[j]=swiglu(value(bf(value(v[2*j])*scale)),value(bf(value(v[2*j+1])*scale)),weights[slot]);
    }else{
        alignas(8) Bf v[4];
        *reinterpret_cast<uint2*>(v)=*reinterpret_cast<const uint2*>(y+size_t(r)*width+c);
        #pragma unroll
        for(int j=0;j<4;++j) results[j]=bf(value(v[j])*scale);
    }
    *reinterpret_cast<uint2*>(out+size_t(slot)*cols+c)=*reinterpret_cast<uint2*>(results);
}

// Associate each large routed slot with the GEMM output row and its final scale.
// Mark small slots explicitly: their BF16 results already live in the normal output.
__global__ void index_down(const int2* map, int tiles, bool large, const int* slots,
                           const int* counts, int rows, const float* maxima,
                           const float* weight_max, float inverse, int* index, float* scales) {
    const int b = blockIdx.x;
    if (b >= tiles) return;
    const int2 entry = map[b];
    const int local = entry.y + threadIdx.x;
    if (local >= counts[entry.x]) return;
    const int slot = slots[entry.x * rows + local];
    index[slot] = large ? b * tile + threadIdx.x : -1;
    if (large) scales[slot] = (maxima[slot] * weight_max[entry.x]) * inverse;
}

// Round each large-expert result at precisely the same BF16 boundary as finish<false>,
// then add the eight routed values in their original order. Each warp reads eight
// adjacent BF16 columns per lane across each expert output row.
__global__ void combine_down(const Bf* big, const Bf* small, const int* index,
                             const float* scales, Bf* output) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= width) return;
    float sum[8]{};
    #pragma unroll
    for (int i = 0; i < top; ++i) {
        const int slot = row * top + i;
        const int mapped = index[slot];
        const bool large = mapped >= 0;
        const Bf* src = large ? big + size_t(mapped) * width : small + size_t(slot) * width;
        alignas(16) Bf values[8];
        *reinterpret_cast<uint4*>(values) = *reinterpret_cast<const uint4*>(src + col);
        const float factor = large ? scales[slot] : 1.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = value(values[j]);
            if (large) x = value(bf(x * factor));
            sum[j] += x;
        }
    }
    alignas(16) Bf values[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) values[j] = bf(sum[j]);
    *reinterpret_cast<uint4*>(output + size_t(row) * width + col) =
        *reinterpret_cast<const uint4*>(values);
}

__global__ void compare_routed_max(const float* first,const float* second,const int2* map,const int* totals,
                                   const int* slots,const int* counts,int rows,unsigned* diff) {
    const int b=blockIdx.x;
    if(b>=totals[0]) return;
    const int2 t=map[b];
    const int local=t.y+threadIdx.x;
    if(local<counts[t.x]){
        const int slot=slots[t.x*rows+local];
        if(__float_as_uint(first[slot])!=__float_as_uint(second[slot])) atomicAdd(diff,1u);
    }
}

// Large experts keep their gated row on chip, quantize it once, and feed DOWN in
// its final tile order. Padding is explicitly zeroed to match the ordinary gather.
template<bool check>
__global__ void link_down(const Bf* y,const int2* map,const int* totals,const int* slots,const int* counts,
                          int rows,const float* maxima,const float* wmax,float inverse,const float* weights,
                          Bf* acts,float* hidden_max,u8* codes,u8* scales) {
    const int r=blockIdx.x, b=r/tile, t=threadIdx.x;
    if(b>=totals[0]) return;
    const int2 ticket=map[b];
    const int local=ticket.y+r%tile;
    u8* out=codes+size_t(r)*(mid/2);
    if(local>=counts[ticket.x]){
        if(t<mid/32) reinterpret_cast<uint4*>(out)[t]=make_uint4(0,0,0,0);
        if(t<mid/64) reinterpret_cast<uint32_t*>(scales)[swizzled_scale<mid>(r,t*4)/4]=0;
        return;
    }
    const int slot=slots[ticket.x*rows+local];
    const float outer=(maxima[slot/top]*wmax[ticket.x])*inverse;
    __shared__ __align__(16) Bf scratch[mid];
    float a=0.f;
    for(int c=2*t;c<mid;c+=256){
        const uint2 pair=*reinterpret_cast<const uint2*>(y+size_t(r)*width+2*c);
        const float2 p=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pair.x));
        const float2 q=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pair.y));
        const Bf v0=swiglu(value(bf(p.x*outer)),value(bf(p.y*outer)),weights[slot]);
        const Bf v1=swiglu(value(bf(q.x*outer)),value(bf(q.y*outer)),weights[slot]);
        const auto both=__halves2bfloat162(v0,v1);
        *reinterpret_cast<__nv_bfloat162*>(scratch+c)=both;
        a=fmaxf(a,fmaxf(fabsf(value(v0)),fabsf(value(v1))));
        if constexpr(check) *reinterpret_cast<__nv_bfloat162*>(acts+size_t(slot)*mid+c)=both;
    }
    __syncthreads();
    quantize_expert_row<true,mid,true,true,false,true>(scratch,nullptr,hidden_max+slot,a,out,scales,r);
}

__global__ void quantize_small_down(Bf* acts,float* maxima,const int2* small,const int* totals,
                                    const int* slots,const int* counts,int rows) {
    const int r=blockIdx.x,b=r/tile;
    if(b>=totals[1]) return;
    const int2 t=small[b];
    const int local=t.y+r%tile;
    if(local>=counts[t.x]) return;
    const int slot=slots[t.x*rows+local];
    Bf* x=acts+size_t(slot)*mid;
    quantize_expert_row<true,mid>(x,x,maxima+slot);
}

// part is no longer live after attention merge; DOWN uses it after W13 finishes.
struct Buffers {
    u8 *codes,*source_sf,*x,*sx,*sw;
    Bf* y;
    int2 *big,*small;
    int* totals;
    void* workspace;
    int capacity;
    u8 *next_codes,*next_scales;
    bool can_link;
    Buffers(float* part,int rows,Bf* attention_table=nullptr) {
        capacity=(rows*top+tile-1)/tile+experts;
        u8* ptr=reinterpret_cast<u8*>(part);
        auto take=[&](size_t bytes){u8* old=ptr;ptr+=(bytes+255)&~size_t(255);return old;};
        const size_t padded=size_t(capacity)*tile;
        const int k=attention_table?mid:width,packed_width=k/2,groups=k/16;
        size_t inputs=rows;
        if(attention_table){
            // DOWN writes its final routed BF16 values at the start of part.
            take(size_t(rows)*top*width*sizeof(Bf));
            inputs*=top;
            if(padded*width>size_t(rows)*heads*1024) throw std::logic_error("DOWN output exceeds idle attention table");
        }
        codes=take(inputs*packed_width);source_sf=take(inputs*groups);
        x=take(padded*packed_width);sx=take(padded*groups);
        y=attention_table?attention_table:reinterpret_cast<Bf*>(take(padded*width*sizeof(Bf)));
        sw=take(size_t(experts)*width*groups);
        big=reinterpret_cast<int2*>(take(capacity*sizeof(int2)));small=reinterpret_cast<int2*>(take(capacity*sizeof(int2)));
        totals=reinterpret_cast<int*>(take(2*sizeof(int)));workspace=take(workspace_bytes);
        if(size_t(ptr-reinterpret_cast<u8*>(part))>size_t(rows)*top*width*sizeof(float))
            throw std::logic_error("W13 scratch exceeds attention buffer");
        // Both projections agree on the same addresses, protected until DOWN consumes them.
        const size_t bytes=size_t(rows)*top*width*sizeof(float);
        next_scales=reinterpret_cast<u8*>(part)+bytes-padded*(mid/16);
        next_codes=next_scales-padded*(mid/2);
        can_link=next_codes>=ptr && (reinterpret_cast<uintptr_t>(next_codes)%256==0)
            && (reinterpret_cast<uintptr_t>(next_scales)%256==0);
    }
};

struct Gemm {
    cublasLtHandle_t handle=nullptr;
    cublasLtMatmulPreference_t pref=nullptr;
    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t weight=nullptr;
    struct Shape {
        cublasLtMatrixLayout_t input=nullptr,output=nullptr;
        cublasLtMatmulHeuristicResult_t pick{};
    } shapes[max_batch/tile+1]{};
    int* host_counts=nullptr;
    cudaEvent_t ready=nullptr;
    int threshold=192;
    int k=width;
    void init(int cutoff,int inner=width) {
        if(const char* mode=std::getenv("TF_INKLING_NVFP4_GROUPS"))group_mask=std::atoi(mode);
        check_group=std::getenv("TF_INKLING_NVFP4_GROUP_CHECK")!=nullptr;
        if(const char* s=std::getenv(inner==width?"TF_INKLING_GROUP_UP":"TF_INKLING_GROUP_DOWN")) mode=std::atoi(s);
        if(mode<0 || mode>7)throw std::invalid_argument("invalid grouped schedule");
        measure=std::getenv("TF_INKLING_GROUP_SCHEDULE_MICRO")!=nullptr;
        k=inner;
        threshold=cutoff;
        CUDA(cudaMallocHost(&host_counts,experts*sizeof(int)));
        CUDA(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        BLAS(cublasLtCreate(&handle));
        BLAS(cublasLtMatmulPreferenceCreate(&pref));
        BLAS(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace_bytes,sizeof(workspace_bytes)));
        BLAS(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        const cublasOperation_t trans=CUBLAS_OP_T;
        BLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        const auto mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        BLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
        BLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
        BLAS(cublasLtMatrixLayoutCreate(&weight,CUDA_R_4F_E2M1,k,width,k));
    }
    ~Gemm(){
        for(auto& s:shapes){if(s.input)cublasLtMatrixLayoutDestroy(s.input);if(s.output)cublasLtMatrixLayoutDestroy(s.output);}
        if(weight)cublasLtMatrixLayoutDestroy(weight);
        if(op)cublasLtMatmulDescDestroy(op);
        if(pref)cublasLtMatmulPreferenceDestroy(pref);
        if(handle)cublasLtDestroy(handle);
        if(ready)cudaEventDestroy(ready);
        if(host_counts)cudaFreeHost(host_counts);
    }
    void read_counts(const int* counts,cudaStream_t stream) {
        CUDA(cudaMemcpyAsync(host_counts,counts,experts*sizeof(int),cudaMemcpyDeviceToHost,stream));
        CUDA(cudaEventRecord(ready,stream));
    }
    bool checked_first=false, checked_tail=false;
    int group_mask=0,samples=0,mode=0;
    bool measure=false;
    bool check_group=false;
    void multiply(const Packed& w,Buffers& v,cudaStream_t stream,const int* device_counts,const int* counts,int rows,int physical) {
        if(!counts){ CUDA(cudaEventSynchronize(ready)); counts=host_counts; }
        if(!(group_mask & (k==width?1:2))){ original(w,v,stream,counts);return; }
        size_t padded=0;
        int active=0;
        for(int i=0;i<experts;++i)if(counts[i]>=threshold){
            const int blocks=(counts[i]+tile-1)/tile;
            if(blocks>max_batch/tile)throw std::runtime_error("invalid grouped prefill expert length");
            padded+=size_t(blocks)*tile;++active;
        }
        if(padded>size_t(v.capacity)*tile)throw std::runtime_error("invalid grouped prefill total length");
        if(!active)return;
        bool& checked=rows==16384?checked_first:checked_tail;
        bool proof=check_group && !checked;
        std::vector<uint16_t> ref;
        const size_t length=padded*width;
        if(proof){
            original(w,v,stream,counts); ref.resize(length);
            CUDA(cudaMemcpyAsync(ref.data(),v.y,length*2,cudaMemcpyDeviceToHost,stream));
            CUDA(cudaStreamSynchronize(stream));
            CUDA(cudaMemsetAsync(v.y,0xa5,length*2,stream));
        }
        auto launch=[&](int m){
            auto call=m&4?inkling_grouped_nvfp4_pp:inkling_grouped_nvfp4;
            int status=call(device_counts,threshold,active,width,k,v.x,w.data,v.sx,v.sw,v.y,v.workspace,workspace_bytes,stream,m);
            if(status)throw std::runtime_error("grouped operator schedule error "+std::to_string(status));
        };
        if(measure && physical==0 && rows==16384 && ++samples==7){
            uint16_t* saved=nullptr;unsigned* errors=nullptr;cudaEvent_t a,b;
            CUDA(cudaMalloc(&saved,length*2));CUDA(cudaMalloc(&errors,sizeof(unsigned)));
            CUDA(cudaEventCreate(&a));CUDA(cudaEventCreate(&b));
            launch(0);CUDA(cudaMemcpyAsync(saved,v.y,length*2,cudaMemcpyDeviceToDevice,stream));
            CUDA(cudaMemsetAsync(errors,0,sizeof(unsigned),stream));
            compare<<<1,32,0,stream>>>(saved,saved,32,errors,true);
            unsigned neg=0;CUDA(cudaMemcpyAsync(&neg,errors,4,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));
            if(neg!=1)throw std::runtime_error("group schedule control missed bit");
            auto timed=[&](int m){CUDA(cudaEventRecord(a,stream));launch(m);CUDA(cudaEventRecord(b,stream));CUDA(cudaEventSynchronize(b));
                float ms=0;CUDA(cudaEventElapsedTime(&ms,a,b));return ms;};
            for(int m=1;m<8;++m){
                CUDA(cudaMemsetAsync(v.y,0xa5,length*2,stream));launch(m);
                CUDA(cudaMemsetAsync(errors,0,4,stream));
                compare<<<(length+255)/256,256,0,stream>>>(saved,reinterpret_cast<const uint16_t*>(v.y),length,errors);
                unsigned diff=0;CUDA(cudaMemcpyAsync(&diff,errors,4,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));
                if(diff){std::fprintf(stderr,"INKLING_GROUP_SCHEDULE k=%d mode=%d elements=%zu diff=%u\n",k,m,length,diff);continue;}
                for(int it=0;it<4;++it){
                    float old,now;if(it%2){now=timed(m);old=timed(0);}else{old=timed(0);now=timed(m);}
                    std::fprintf(stderr,"INKLING_GROUP_SCHEDULE k=%d mode=%d rep=%d elements=%zu diff=0 negative=1 old_ms=%.5f new_ms=%.5f\n",k,m,it,length,old,now);
                }
            }
            CUDA(cudaEventDestroy(a));CUDA(cudaEventDestroy(b));CUDA(cudaFree(errors));CUDA(cudaFree(saved));std::fflush(stderr);
        }
        launch(mode);
        if(proof){
            std::vector<uint16_t> got(length);
            CUDA(cudaMemcpyAsync(got.data(),v.y,length*2,cudaMemcpyDeviceToHost,stream));
            CUDA(cudaStreamSynchronize(stream));
            size_t diff=0,first=0;
            for(size_t i=0;i<length;++i)if(ref[i]!=got[i]){if(!diff)first=i;++diff;}
            got[0]^=1;
            bool detected=ref[0]!=got[0];
            std::fprintf(stderr,"INKLING_GROUP_RAW rows=%d width=%d k=%d groups=%d elements=%zu diff=%zu first=%zu old=%04x new=%04x negative=%d\n",
                         rows,width,k,active,length,diff,first,ref[first],unsigned(got[first]^(first==0)),int(detected));std::fflush(stderr);
            if(diff || !detected)throw std::runtime_error("grouped NVFP4 raw output differs");
            checked=true;
        }
    }
    void original(const Packed& w,Buffers& v,cudaStream_t stream,const int* counts) {
        if(!counts){ CUDA(cudaEventSynchronize(ready)); counts=host_counts; }
        const float alpha=1.f,beta=0.f;
        size_t offset=0;
        for(int e=0;e<experts;++e){
            const int n=counts[e];
            if(n<threshold) continue;
            const int blocks=(n+tile-1)/tile;
            if(blocks>max_batch/tile || offset/tile+blocks>size_t(v.capacity))
                throw std::runtime_error("invalid W13 routed group size");
            auto& s=shapes[blocks];
            const size_t wrow=size_t(e)*width;
            const int groups=k/16,packed_width=k/2;
            const u8 *as=v.sw+wrow*groups,*bs=v.sx+offset*groups;
            BLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&as,sizeof(as)));
            BLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&bs,sizeof(bs)));
            if(!s.input){
                BLAS(cublasLtMatrixLayoutCreate(&s.input,CUDA_R_4F_E2M1,k,blocks*tile,k));
                BLAS(cublasLtMatrixLayoutCreate(&s.output,CUDA_R_16BF,width,blocks*tile,width));
                int found=0;
                BLAS(cublasLtMatmulAlgoGetHeuristic(handle,op,weight,s.input,s.output,s.output,pref,1,&s.pick,&found));
                if(found!=1 || s.pick.state!=CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("no SM120 NVFP4 W13 algorithm for group size "+std::to_string(blocks*tile));
            }
            Bf* y=v.y+offset*width;
            BLAS(cublasLtMatmul(handle,op,&alpha,w.data+wrow*packed_width,weight,v.x+offset*packed_width,s.input,
                               &beta,y,s.output,y,s.output,&s.pick.algo,v.workspace,workspace_bytes,stream));
            offset+=size_t(blocks)*tile;
        }
    }
};
} // namespace w13
