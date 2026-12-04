// Native SM120 grouped NVFP4 prefill for routed experts. The caller owns all allocations.
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include <cstdio>
#if GROUP_PING
#define bf_group bf_group_ping
#define inkling_grouped_nvfp4 inkling_grouped_nvfp4_pp
#endif
namespace bf_group {
using namespace cute;
using Shape3=Shape<int,int,int>;
using Problem=cutlass::gemm::GroupProblemShape<Shape3>;
using FP4=cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using BF=cutlass::bfloat16_t;
using R=cutlass::layout::RowMajor;
using C=cutlass::layout::ColumnMajor;
using GroupTile=Shape<_128,_128,_128>;
using Cluster=Shape<_1,_1,_1>;
using Arch=cutlass::arch::Sm120;
using Op=cutlass::arch::OpClassBlockScaledTensorOp;
using Epi=typename cutlass::epilogue::collective::CollectiveBuilder<Arch,Op,GroupTile,Cluster,
 cutlass::epilogue::collective::EpilogueTileAuto,float,float,BF,R*,8,BF,R*,8,
 cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
#if GROUP_PING
using Schedule=cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong;
#else
using Schedule=cutlass::gemm::collective::KernelScheduleAuto;
#endif
using Main=typename cutlass::gemm::collective::CollectiveBuilder<Arch,Op,FP4,R*,32,FP4,C*,32,float,GroupTile,Cluster,
 cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epi::SharedStorage)>,Schedule>::CollectiveOp;
using K=cutlass::gemm::kernel::GemmUniversal<Problem,Main,Epi>;
using G=cutlass::gemm::device::GemmUniversalAdapter<K>;
using S=typename Main::Sm1xxBlkScaledConfig;
using SF=typename Main::ElementSF;
constexpr int max_experts=128;
struct Meta {
 Shape3 shapes[max_experts];
 G::ElementA const* a[max_experts];
 G::ElementB const* b[max_experts];
 SF const* sa[max_experts];
 SF const* sb[max_experts];
 BF const* c[max_experts];
 BF* d[max_experts];
 K::InternalStrideA da[max_experts];
 K::InternalStrideB db[max_experts];
 K::InternalStrideC dc[max_experts];
 K::InternalStrideD dd[max_experts];
 Main::InternalLayoutSFA la[max_experts];
 Main::InternalLayoutSFB lb[max_experts];
};
__global__ void build_meta(Meta* meta,int const* counts,int threshold,int n,int k,
 unsigned char const* x,unsigned char const* w,unsigned char const* sx,unsigned char const* sw,BF* y){
 const int e=threadIdx.x;
 __shared__ int tiles[max_experts];
 tiles[e]=counts[e]>=threshold?(counts[e]+127)/128:0;
 __syncthreads();
 if(!tiles[e])return;
 int g=0;size_t row=0;
 for(int i=0;i<e;++i){g+=(tiles[i]!=0);row+=128*tiles[i];}
 const int m=tiles[e]*128;
 size_t wr=size_t(e)*n;
 meta->shapes[g]=make_shape(m,n,k);
 meta->a[g]=reinterpret_cast<G::ElementA const*>(x+row*(k/2));
 meta->b[g]=reinterpret_cast<G::ElementB const*>(w+wr*(k/2));
 meta->sa[g]=reinterpret_cast<SF const*>(sx+row*(k/16));
 meta->sb[g]=reinterpret_cast<SF const*>(sw+wr*(k/16));
 meta->c[g]=meta->d[g]=y+row*n;
 meta->da[g]=cutlass::make_cute_packed_stride(K::InternalStrideA{},{m,k,1});
 meta->db[g]=cutlass::make_cute_packed_stride(K::InternalStrideB{},{n,k,1});
 meta->dc[g]=cutlass::make_cute_packed_stride(K::InternalStrideC{},{m,n,1});
 meta->dd[g]=cutlass::make_cute_packed_stride(K::InternalStrideD{},{m,n,1});
 meta->la[g]=S::tile_atom_to_shape_SFA(make_shape(m,n,k,1));
 meta->lb[g]=S::tile_atom_to_shape_SFB(make_shape(m,n,k,1));
}
}
extern "C" int inkling_grouped_nvfp4(const int* device_counts,int threshold,int groups,int n,int k,
 const unsigned char* x,const unsigned char* w,const unsigned char* sx,const unsigned char* sw,void* y,
 void* scratch,size_t bytes,cudaStream_t stream,int flags) {
 using namespace bf_group;
 if(!groups)return 0;
 const size_t start=(sizeof(Meta)+255)&~size_t(255);
 if(start>=bytes || groups>max_experts)return -1;
 auto* m=static_cast<Meta*>(scratch);
 build_meta<<<1,max_experts,0,stream>>>(m,device_counts,threshold,n,k,x,w,sx,sw,static_cast<BF*>(y));
 if(cudaGetLastError()!=cudaSuccess)return -2;
 cutlass::KernelHardwareInfo hw{};
 hw.device_id=0;
 static const int sm_count=cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
 hw.sm_count=sm_count;
 decltype(G::Arguments{}.epilogue.thread) fusion{};
 fusion.alpha=1;fusion.beta=0;
 G::Arguments args{cutlass::gemm::GemmUniversalMode::kGrouped,{groups,m->shapes,nullptr},
   {m->a,m->da,m->b,m->db,m->sa,m->la,m->sb,m->lb},{fusion,m->c,m->dc,m->d,m->dd},hw,{}};
 using Order=decltype(args.scheduler.raster_order);
 args.scheduler.raster_order=(flags&1)?Order::AlongN:Order::AlongM;
 args.scheduler.max_swizzle_size=(flags&2)?4:1;
 if(G::get_workspace_size(args)>bytes-start)return -3;
 G op;
 auto res=op.can_implement(args);
 if(res==cutlass::Status::kSuccess)res=op.initialize(args,static_cast<unsigned char*>(scratch)+start,stream);
 if(res==cutlass::Status::kSuccess)res=op.run(stream);
 return static_cast<int>(res);
}
