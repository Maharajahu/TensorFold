#pragma once
namespace tf_inkling_mini {
// Preserve the original descriptor ordering: first contributing slot, then adjacent pairs.
// One shared 32-bit ballot per expert per warp handles up to sixteen top-eight tokens.
__global__ void plan_wide_verify(const int* ids,int routes,unsigned long long* groups) {
    __shared__ unsigned bits[128][4];
    __shared__ int subtotal[4],rank0[128];
    unsigned full=0xffffffff;int t=threadIdx.x,w=t/32,l=t%32;
    #pragma unroll
    for(int i=0;i<4;++i)bits[t][i]=0;
    if(t<routes)groups[t]=0;
    __syncthreads();
    int expert=t<routes?ids[t]:128;
    unsigned same=__match_any_sync(full,expert);
    if(expert<128 && l==__ffs(same)-1)bits[expert][w]=same;
    __syncthreads();
    unsigned m[4];int count=0,first=128,earlier=0,next=128;
    #pragma unroll
    for(int j=0;j<4;++j) {
        unsigned mask=bits[t<routes?expert:0][j];m[j]=mask;
        int n=__popc(mask);count+=n;
        if(mask && first==128)first=32*j+__ffs(mask)-1;
        if(j<w)earlier+=n;
        if(j==w)earlier+=__popc(mask&((1u<<l)-1));
        unsigned later=j<w?0:(j==w?mask&~((1u<<l)|((1u<<l)-1)):mask);
        if(later && next==128)next=32*j+__ffs(later)-1;
    }
    int need=t<routes && t==first ? (count+1)/2:0,p=need;
    for(int offset=1;offset<32;offset*=2){int other=__shfl_up_sync(full,p,offset);if(l>=offset)p+=other;}
    if(l==31)subtotal[w]=p;
    __syncthreads();
    for(int j=0;j<w;++j)p+=subtotal[j];
    rank0[t]=p-need;
    __syncthreads();
    if(t<routes && earlier%2==0){
        const auto second=next==128?0ull:static_cast<unsigned long long>(next+1);
        groups[rank0[first]+earlier/2]=unsigned(t+1)|(second<<32);
    }
}
}
