#include "schemes.hpp"

namespace Purification
{
    template<typename blas_impl>
    DMPSchemeBase<blas_impl>::~DMPSchemeBase()
    {

    };

    template class DMPSchemeBase<cpuBLAS::cpu_BLAS>;
    template class DMPSchemeBase<gpuBLAS::gpu_BLAS>;
} // namespace Purification
