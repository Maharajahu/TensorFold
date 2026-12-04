// Match an installed heuristic result on the measured CUDA library. A different
// library or missing plan always uses the existing cuBLAS route.
struct PromptProjectionPlans {
    struct Shape {
        int rows,n,segment;
        std::array<unsigned char,sizeof(cublasLtMatmulAlgo_t)> signature;
        cublasLtMatrixLayout_t weight=nullptr,input=nullptr,output=nullptr;
        bool tried=false,found=false;
        cublasLtMatmulAlgo_t algo{};
    };
    Shape shapes[3]={
#include "dense_shapes.inc"
    };
    bool enabled=std::getenv("BF_PROMPT_LT") && std::atoi(std::getenv("BF_PROMPT_LT"))==1;
    bool audit=enabled && std::getenv("BF_PROMPT_LT_AUDIT")!=nullptr;
    cublasLtHandle_t handle=nullptr;
    cublasLtMatmulDesc_t op=nullptr;
    ~PromptProjectionPlans(){
        for(auto& s:shapes){
            if(s.output)cublasLtMatrixLayoutDestroy(s.output);
            if(s.input)cublasLtMatrixLayoutDestroy(s.input);
            if(s.weight)cublasLtMatrixLayoutDestroy(s.weight);
        }
        if(op)cublasLtMatmulDescDestroy(op);
        if(handle)cublasLtDestroy(handle);
    }
    void resolve(Shape& s){
        s.tried=true;
        if(cublasLtGetVersion()!=130700)return;
        if(!handle){
            BLAS(cublasLtCreate(&handle));
            BLAS(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
            const auto trans=CUBLAS_OP_T;
            BLAS(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        }
        const int k=2304,count=s.rows/s.segment;
        const auto layout=[&](cublasLtMatrixLayout_t* x,int r,int c,int64_t skip){
            BLAS(cublasLtMatrixLayoutCreate(x,CUDA_R_16BF,r,c,r));
            if(count>1){
                BLAS(cublasLtMatrixLayoutSetAttribute(*x,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&count,sizeof(count)));
                BLAS(cublasLtMatrixLayoutSetAttribute(*x,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&skip,sizeof(skip)));
            }
        };
        layout(&s.weight,k,s.n,0);layout(&s.input,k,s.segment,int64_t(k)*s.segment);
        layout(&s.output,s.n,s.segment,int64_t(s.n)*s.segment);
        int device=0,sm_count=0;
        CUDA(cudaGetDevice(&device));CUDA(cudaDeviceGetAttribute(&sm_count,cudaDevAttrMultiProcessorCount,device));
        if(sm_count!=170)return;
        // cuBLASLt documents this descriptor as serializable within the same library version.
        std::memcpy(&s.algo,s.signature.data(),sizeof(s.algo));
        cublasLtMatmulHeuristicResult_t verified{};
        const auto status=cublasLtMatmulAlgoCheck(handle,op,s.weight,s.input,s.output,s.output,&s.algo,&verified);
        s.found=(status==CUBLAS_STATUS_SUCCESS && verified.state==CUBLAS_STATUS_SUCCESS && verified.workspaceSize==0);
        std::fprintf(stderr,"BF_PROMPT_LT rows=%d n=%d batch_rows=%d enabled=%d\n",s.rows,s.n,s.segment,int(s.found));
    }
    bool issue(const Bf* w,const Bf* x,Bf* y,int rows,int n,cudaStream_t stream){
        if(!enabled)return false;
        for(auto& s:shapes)if(s.rows==rows && s.n==n){
            if(!s.tried)resolve(s);
            if(!s.found)return false;
            const float one=1,zero=0;
            auto status=cublasLtMatmul(handle,op,&one,w,s.weight,x,s.input,&zero,y,s.output,y,s.output,&s.algo,nullptr,0,stream);
            if(status==CUBLAS_STATUS_NOT_SUPPORTED){s.found=false;return false;}
            BLAS(status);return true;
        }
        return false;
    }
};
