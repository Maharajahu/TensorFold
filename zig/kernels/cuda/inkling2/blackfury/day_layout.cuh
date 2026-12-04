#pragma once
namespace day_layout {
// A 128-row scale block never exchanges bytes with a different block.
template<int k,bool prepare,int threads>
__global__ void permute(unsigned char* scales){
    constexpr int packed_columns=k/64;
    constexpr int entries=128*packed_columns;
    __shared__ unsigned tile[entries];
    unsigned* base=reinterpret_cast<unsigned*>(scales)+size_t(blockIdx.x)*entries;
    for(int i=threadIdx.x;i<entries;i+=threads)tile[i]=base[i];
    __syncthreads();
    for(int raw=threadIdx.x;raw<entries;raw+=threads){
        const int row=raw/packed_columns, col=raw%packed_columns;
        const int folded=(col*32+(row&31))*4+(row>>5);
        if constexpr(prepare)base[folded]=tile[raw];
        else base[raw]=tile[folded];
    }
}
}
