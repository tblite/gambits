#pragma once
#include <linalg.hpp>
#include <tcgmblas.hpp>
#include <tcgmblas.h>
#include <timer.hpp>
#include <runtime.hpp>

namespace Purification
{
    using namespace tcgmtensor;

    
    namespace gpuBLAS
    {
        using namespace tcgmtensor::gpu;
        struct gpu_BLAS{
    
        };
    };
    namespace cpuBLAS
    {
        using namespace tcgmtensor::cpu;
        struct cpu_BLAS{
            
        };    
    };
           
} // namespace Purification
