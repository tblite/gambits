#pragma once
#include <linalg.hpp>
#include <tcgmblas.hpp>
#include <tcgmblas.h>
#include <timer.hpp>
#ifdef _CUDA
#include <runtime.hpp>
#endif

namespace Purification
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
