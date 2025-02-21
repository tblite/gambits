#include "schemes.hpp"

namespace Purification
{
    template<typename blas_impl>
    DMPSchemeBase<blas_impl>::~DMPSchemeBase()
    {

    };

    template class DMPSchemeBase<cpuBLAS::cpu_BLAS>;
#ifdef _CUDA
    template class DMPSchemeBase<gpuBLAS::gpu_BLAS>;
#endif
} // namespace Purification
