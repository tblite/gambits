#include "base.hpp"

namespace Purification
{
    template<typename blas_impl>
    PolynomialFactory<blas_impl>::PolynomialFactory(const size_t ndim, std::shared_ptr<Run> &blas_rt, std::shared_ptr<Timer> &timer)
        {
            timer_ = timer;
            ndim_ = ndim;
            cudart_ = blas_rt;
        };
    template<typename blas_impl>
    PolynomialFactory<blas_impl>::~PolynomialFactory()
    {

    };

    template class PolynomialFactory<cpuBLAS::cpu_BLAS>;
#ifdef _CUDA
    template class PolynomialFactory<gpuBLAS::gpu_BLAS>;
#endif
} // namespace Purification
