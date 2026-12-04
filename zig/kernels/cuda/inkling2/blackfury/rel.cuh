template<int columns_per_thread,int tile,int rows_per_block,bool shuffle>
__global__ void relative_rows(const uint16_t* rel,const uint16_t* weights,uint16_t* output,int rows) {
    const int lane=threadIdx.x&31;
    const int first=blockIdx.x*rows_per_block;
    const int column0=blockIdx.y*tile+threadIdx.x*columns_per_thread;
    uint32_t pairs[rows_per_block];
    float sums[rows_per_block][columns_per_thread]={};
    if constexpr(shuffle){
        for(int i=0;i<rows_per_block;++i){
            pairs[i]=(lane<8 && first+i<rows)?
                reinterpret_cast<const uint32_t*>(rel+size_t(first+i)*16)[lane]:0u;
        }
    }
    #pragma unroll
    for(int j=0;j<16;++j){
        uint16_t values[columns_per_thread];
        if constexpr(columns_per_thread==4){
            const uint2 v=*reinterpret_cast<const uint2*>(weights+j*1024+column0);
            values[0]=uint16_t(v.x);values[1]=uint16_t(v.x>>16);values[2]=uint16_t(v.y);values[3]=uint16_t(v.y>>16);
        }else if constexpr(columns_per_thread==2){
            const uint32_t v=*reinterpret_cast<const uint32_t*>(weights+j*1024+column0);
            values[0]=uint16_t(v);values[1]=uint16_t(v>>16);
        }else values[0]=weights[j*1024+column0];
        #pragma unroll
        for(int i=0;i<rows_per_block;++i){
            float x;
            if constexpr(shuffle){
                const unsigned bits=__shfl_sync(0xffffffffu,pairs[i],j/2);
                x=ink2::bf(uint16_t(bits>>(16*(j&1))));
            }else x=(first+i<rows) ? ink2::bf(rel[size_t(first+i)*16+j]) : 0.0f;
            #pragma unroll
            for(int d=0;d<columns_per_thread;++d)sums[i][d]=__fmaf_rn(x,ink2::bf(values[d]),sums[i][d]);
        }
    }
    #pragma unroll
    for(int i=0;i<rows_per_block;++i)if(first+i<rows){
        auto dst=output+size_t(first+i)*1024+column0;
        if constexpr(columns_per_thread==4){
            *reinterpret_cast<uint2*>(dst)=make_uint2(ink2::pack(ink2::tobf(sums[i][0]),ink2::tobf(sums[i][1])),
                                                       ink2::pack(ink2::tobf(sums[i][2]),ink2::tobf(sums[i][3])));
        }else if constexpr(columns_per_thread==2){
            *reinterpret_cast<uint32_t*>(dst)=ink2::pack(ink2::tobf(sums[i][0]),ink2::tobf(sums[i][1]));
        }else dst[0]=ink2::tobf(sums[i][0]);
    }
}
