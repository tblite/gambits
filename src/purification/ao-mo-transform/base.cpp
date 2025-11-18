#include "base.hpp"

namespace Purification
{
    template<typename blas_impl>
    AOMOTransformer<blas_impl>::AOMOTransformer(const int ndim, std::shared_ptr<Run>& blas_rt, std::shared_ptr<Timer>& timer) :
    ndim_{ndim}, X_(Shape{ndim, ndim})
    {
        timer_ = timer;   
    };
    
    template<typename blas_impl>
    AOMOTransformer<blas_impl>::~AOMOTransformer()
    {

    };

    template class AOMOTransformer<cpuBLAS::cpu_BLAS>;
#ifdef _CUDA    
    template class AOMOTransformer<gpuBLAS::gpu_BLAS>;
#endif
} // namespace Purification
