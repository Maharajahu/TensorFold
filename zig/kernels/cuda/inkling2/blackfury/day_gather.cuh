#pragma once
namespace day_pack {

template<int lanes,int group>
__global__ void gather(const uint4* codes,const u8* scales,const int* destinations,const int* counts,int rows,
                       const int2* big,const int* totals,uint4* out,u8* sf) {
    const int local=threadIdx.x/lanes,lane=threadIdx.x%lanes,row=blockIdx.x*group+local,block=row/128;
    if(block>=totals[0])return;
    const auto map=big[block];const int j=map.y+(row&127);const bool live=j<counts[map.x];
    const int input=live?destinations[map.x*rows+j]/top:0;
    for(int i=lane;i<width/32;i+=lanes)out[size_t(row)*(width/32)+i]=live?codes[size_t(input)*(width/32)+i]:make_uint4(0,0,0,0);
    for(int i=lane;i<width/64;i+=lanes)reinterpret_cast<unsigned*>(sf)[w13::swizzled_scale<width>(row,i*4)/4]=
        live?reinterpret_cast<const unsigned*>(scales)[size_t(input)*(width/64)+i]:0;
}

}
