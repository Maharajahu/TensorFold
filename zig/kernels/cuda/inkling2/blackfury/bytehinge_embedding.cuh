// ByteHinge lossless BF16 row codec from BLACKFURY Exact v1.0.6, specialized
// for the Inkling input embedding. All consumer arithmetic stays in normalize_embedding_row.
namespace bytehinge {
constexpr unsigned groups = width / 8;
// These fixed bases maximize 8/16-code coverage of the actual Inkling embedding.
// Outlying exponents of any representable BF16 value use the original 16-bit exception path.
constexpr unsigned base3 = 121, base4 = 114;
static_assert(width % 32 == 0 && width < 65536, "ByteHinge row layout");
struct Descriptor { uint32_t offset16, info; };
constexpr uint32_t tag_shift = 30, count_mask = 0x3fffffff;
struct alignas(16) Words { uint16_t x[8]; };
struct alignas(8) Bytes { uint8_t x[8]; };

__device__ __forceinline__ unsigned expbits(unsigned tag) {return tag == 1 ? 3 : 4;}
__device__ __forceinline__ unsigned base_exp(unsigned tag) {return tag == 1 ? base3 : base4;}

extern "C" __global__ void bh_embed_pack(const Words* raw, uint8_t* heap,
        const Descriptor* desc, uint32_t first, unsigned* errors) {
    const auto d=desc[first+blockIdx.x];
    const auto tag=d.info>>tag_shift, patches=d.info&count_mask;
    uint8_t* row=heap+size_t(d.offset16)*16;
    const Words* src=raw+blockIdx.x*groups;
    if (tag==0) {
        for(unsigned g=threadIdx.x; g<groups; g+=blockDim.x) reinterpret_cast<Words*>(row)[g]=src[g];
        return;
    }
    const auto n=expbits(tag), base=base_exp(tag), mask=(1u<<n)-1;
    unsigned* exceptions=reinterpret_cast<unsigned*>(row+width+groups*n);
    __shared__ unsigned next;
    if(threadIdx.x==0) next=0;
    __syncthreads();
    for(unsigned g=threadIdx.x; g<groups; g+=blockDim.x) {
        const Words vals=src[g]; Bytes sm{}; unsigned packed=0;
        #pragma unroll
        for(unsigned i=0;i<8;++i) {
            const unsigned w=vals.x[i], exponent=(w>>7)&255u;
            sm.x[i]=(w&127u)|((w>>8)&128u);
            const unsigned code=exponent-base;
            if(code>mask) {
                const auto at=atomicAdd(&next,1u);
                if(at<patches) exceptions[at]=((8*g+i)<<16)|w;
            }
            packed|=(code&mask)<<(n*i);
        }
        reinterpret_cast<Bytes*>(row)[g]=sm;
        for(unsigned j=0;j<n;++j) row[width+j*groups+g]=packed>>(j*8);
    }
    __syncthreads();
    if(threadIdx.x==0 && next!=patches) atomicAdd(errors,1u);
}

__device__ __forceinline__ void restore_row(const uint8_t* heap, const Descriptor* desc, unsigned index, Words* dst) {
    const auto d=desc[index]; const uint8_t* row=heap+size_t(d.offset16)*16;
    const unsigned tag=d.info>>tag_shift, patches=d.info&count_mask;
    constexpr unsigned begin=0, end=groups;
    if (tag==0) {
        for(unsigned g=begin+threadIdx.x; g<end; g+=blockDim.x) dst[g]=reinterpret_cast<const Words*>(row)[g];
        return;
    }
    const unsigned n=expbits(tag), base=base_exp(tag), mask=(1u<<n)-1;
    for(unsigned g=begin+threadIdx.x; g<end; g+=blockDim.x) {
        const Bytes sm=reinterpret_cast<const Bytes*>(row)[g];
        unsigned codes=0;
        for(unsigned j=0;j<n;++j) codes|=unsigned(row[width+j*groups+g])<<(8*j);
        Words values;
        #pragma unroll
        for(unsigned i=0;i<8;++i) {
            const unsigned exp=base+((codes>>(i*n))&mask);
            values.x[i]=((sm.x[i]&128u)<<8)|(exp<<7)|(sm.x[i]&127u);
        }
        dst[g]=values;
    }
    if(patches) {
        __syncthreads();
        const unsigned* patch=reinterpret_cast<const unsigned*>(row+width+groups*n);
        for(unsigned i=threadIdx.x;i<patches;i+=blockDim.x) {
            const unsigned p=patch[i];
            reinterpret_cast<uint16_t*>(dst)[p>>16]=uint16_t(p);
        }
    }
}

__global__ void restore_batch(const uint8_t* heap, const Descriptor* desc, unsigned first, Words* output) {
    restore_row(heap, desc, first + blockIdx.x, output + size_t(blockIdx.x) * groups);
}
__global__ void normalized_lookup(const uint8_t* heap, const Descriptor* desc, const uint32_t* ids,
                                  const Bf* gamma, float* out) {
    __shared__ Words row[groups];
    __shared__ float partial[8];
    restore_row(heap, desc, ids[blockIdx.x], row);
    __syncthreads();
    normalize_embedding_row(reinterpret_cast<const Bf*>(row), gamma, out + size_t(blockIdx.x)*width, partial);
}
extern "C" __global__ void bh_embed_equal(const uint4* a,const uint4* b,unsigned vectors,unsigned* errors) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<vectors) {
        const uint4 x=a[i],y=b[i];
        if ((x.x^y.x)|(x.y^y.y)|(x.z^y.z)|(x.w^y.w)) atomicAdd(errors,1u);
    }
}
} // namespace bytehinge
