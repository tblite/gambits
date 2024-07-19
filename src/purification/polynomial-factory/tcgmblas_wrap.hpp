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
            typedef BLAS_SIDE SIDE;
            typedef BLAS_UPLO UPLO;
            typedef Runtime Run;
            SIDE Left = BlasLeft;
            SIDE Right = BlasRight;
            UPLO Up = BlasUpper;
            UPLO Lo = BlasLower;
        };
    };
    namespace cpuBLAS
    {
        using namespace tcgmtensor::cpu;
        struct cpu_BLAS{
            typedef BLAS_SIDE SIDE;
            typedef BLAS_UPLO UPLO;
            typedef Runtime Run;
            SIDE Left = BlasLeft;
            SIDE Right = BlasRight;
            UPLO Up = BlasUpper;
            UPLO Lo = BlasLower;
        };    
    };
           
} // namespace Purification
