#pragma once
namespace tf_inkling_mini {
namespace day_control {
template<int mode> __global__ void prepare_three(Streams bank,const float* coeff,int pitch,const float* x,
                                               float* msg,Bf* pair,int rows){
    const int row=blockIdx.x,t=threadIdx.x;
    const size_t off=size_t(row)*width;
    constexpr int imax=width/256;
    float wr[3][max_blocks];
    #pragma unroll
    for(int k=0;k<3;++k){
        #pragma unroll
        for(int j=0;j<max_blocks;++j){
            if(j<bank.count)wr[k][j]=coeff[(size_t(k)*pitch+row)*max_blocks+j];
        }
    }
    __shared__ float partial[4][8];
    float xv[imax],mv[3][imax],sx=0,sm[3]={};
    #pragma unroll
    for(int i=0;i<imax;++i){
        size_t col=off+t+i*256;
        float tmp[3]={};float a=x[col];xv[i]=a;sx+=a*a;
        if constexpr(mode==0){
            for(int j=0;j<bank.count;++j){
                float bv=bank.rows[j][col];
                #pragma unroll
                for(int k=0;k<3;++k)tmp[k]+=wr[k][j]*bv;
            }
        }else{
            #pragma unroll
            for(int j=0;j<max_blocks;++j)if(j<bank.count){
                float bv=bank.rows[j][col];
                #pragma unroll
                for(int k=0;k<3;++k)tmp[k]+=wr[k][j]*bv;
            }
        }
        #pragma unroll
        for(int k=0;k<3;++k){
            mv[k][i]=tmp[k];sm[k]+=tmp[k]*tmp[k];msg[size_t(k)*rows*width+col]=tmp[k];
        }
    }
    float nx=rsqrtf(block_sum(sx,partial[0])/width+1e-6f);float nm[3];
    #pragma unroll
    for(int k=0;k<3;++k)nm[k]=rsqrtf(block_sum(sm[k],partial[k+1])/width+1e-6f);
    #pragma unroll
    for(int i=0;i<imax;++i){
        size_t col=off*2+t+i*256;Bf rx=bf(xv[i]*nx);
        #pragma unroll
        for(int k=0;k<3;++k){
            Bf* o=pair+size_t(k)*rows*width*2;
            o[col]=rx;o[col+width]=bf(mv[k][i]*nm[k]);
        }
    }
}
}
}
