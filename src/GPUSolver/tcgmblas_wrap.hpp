#include <linalg.hpp>
#include <tcgmblas.hpp>
#include <tcgmblas.h>
#include <timer.hpp>
#define _CUDA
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
