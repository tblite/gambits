#include "guesses.hpp"

namespace Purification
{
    template<typename blas_impl>
    DMPDensityGuess<blas_impl>::DMPDensityGuess(size_t ndim, std::shared_ptr<Run>& blas_rt) :
    ndim_{ndim}, diag_(ndim), off_diag_(ndim, 0.0), one_v(ndim, 1.0)
    {
        blas_rt_ = blas_rt;
    };

    template<typename blas_impl>
    DMPDensityGuess<blas_impl>::~DMPDensityGuess()
    {

    };
        template class DMPDensityGuess<cpuBLAS::cpu_BLAS>;
#ifdef _CUDA
    template class DMPDensityGuess<gpuBLAS::gpu_BLAS>;
#endif
} // namespace Purification
