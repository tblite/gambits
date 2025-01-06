#pragma once
#include <linalg.hpp>
#include <lahva.hpp>
#include <lahva.h>
#include <timer.hpp>
#include <runtime.hpp>

namespace BLASwrap
{
    using namespace lahva;

    
    namespace gpuBLAS
    {
        using namespace lahva::gpu;
        struct gpu_BLAS{
    
        };
    };
    namespace cpuBLAS
    {
        using namespace lahva::cpu;
        struct cpu_BLAS{
            
        };    
    };

    template<typename T>
    using CPUAll = StdAllocator<T>;
    template<typename T>
    using GPUAll = CudaDeviceAllocator<T>;

    //template<typename T>
    //using Vector = typename gpu::Vector<T,CPUAll<T>,GPUAll<T>>;
    //template<typename T>
    //using Matrix = typename gpu::Matrix<T,CPUAll<T>,GPUAll<T>>;
    //template<typename T>
    //using LowTriMatrix = typename gpu::LowTriMatrix<T,CPUAll<T>,GPUAll<T>>;

    template<typename blas_impl>
    class TensorFactory
    {
        public: 
            template<typename T>
            using CPUAll = CudaHostAllocator<T>;
            template<typename T>
            using GPUAll = CudaDeviceAsyncAllocator<T>;

            template<typename T>
            using Vector = typename std::conditional<std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value, cpu::Vector<T>, gpu::Vector<T,CPUAll<T>,GPUAll<T>>>::type;
            template<typename T>
            using Matrix = typename std::conditional<std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value, cpu::Matrix<T>, gpu::Matrix<T,CPUAll<T>,GPUAll<T>>>::type;
            template<typename T>
            using LowTriMatrix = typename std::conditional<std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value, cpu::LowTriMatrix<T>, gpu::LowTriMatrix<T,CPUAll<T>,GPUAll<T>>>::type;
            using Timer = typename std::conditional<std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value, CPUTimer, GPUTimer>::type;
            using RunTime = typename std::conditional<std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value, CPURuntime, CudaRuntime>::type;
    };
           
} // namespace Purification
