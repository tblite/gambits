#ifndef GPUSOLVER_TCGMBLAS_WRAP_
#define GPUSOLVER_TCGMBLAS_WRAP_
#include <linalg.hpp>
#include <tcgmblas.hpp>
#include <tcgmblas.h>
#include <timer.hpp>
#ifdef _CUDA
#include <runtime.hpp>
#endif

namespace gpusolver
{
    using namespace tcgmtensor;
#ifdef _CUDA
    namespace gpuBLAS
    {
        using namespace tcgmtensor::gpu;
    }
#endif
    namespace cpuBLAS
    {
        using namespace tcgmtensor::cpu;
    }

} // namespace Purification
#endif