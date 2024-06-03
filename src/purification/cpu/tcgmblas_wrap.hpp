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
    }
    namespace cpuBLAS
    {
        using namespace tcgmtensor::cpu;    
    }
           
} // namespace Purification
