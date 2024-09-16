#include "poly.hpp"
#include "../custom-gpu-kernel/purification_kernels.h"

namespace Purification
{
    namespace Mixed
    {
        
    
    
    using namespace gpuBLAS;
    using namespace cpuBLAS;

    template <>
    PolynomialFactoryMixed<gpu_BLAS>::PolynomialFactoryMixed(const size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer) : 
    PolynomialFactory{ndim, blas_rt, timer}, 
    P_(Shape(ndim, ndim)),
    P_diag_(ndim)
    {
        cudart_ = std::dynamic_pointer_cast<Run>(blas_rt);
        if (cudart_->asyncCopy())
        {
            cudart_->createStream();  
        }
        P_.allocateGPU(*cudart_);
        P_diag_.allocateGPU(*cudart_); 
    };

    template <>
    PolynomialFactoryMixed<cpu_BLAS>::PolynomialFactoryMixed(const size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer) : 
    PolynomialFactory{ndim, blas_rt, timer}, 
    P_(Shape(ndim, ndim)),
    P_diag_(ndim)
    {
        cudart_ = std::dynamic_pointer_cast<Run>(blas_rt);
    };

    template <>
    PolynomialFactoryMixed<gpu_BLAS>::~PolynomialFactoryMixed() 
    {
        P_.deallocateGPU(*cudart_);
        P_diag_.deallocateGPU(*cudart_);  
    };

    template <>
    PolynomialFactoryMixed<cpu_BLAS>::~PolynomialFactoryMixed() 
    {

    };

    template <typename blas_impl>
    double PolynomialFactoryMixed<blas_impl>::GetTraceP()
    {
        traceP_ = 0.0;
        traceP_ = ComputeTrace(*cudart_, P_diag_);
        return traceP_;
    }

    // compute trace of density matrix
    // use GPU kernels to compute trace w/o pulling the entire matrix back to the CPU
    template <typename blas_impl>
    double PolynomialFactoryMixed<blas_impl>::ComputeTrace_(const Vector<double> &vec)
    {
        double trace = 0.0;
        timer_->push("trace");
        trace = ComputeTrace(*cudart_, vec);
        timer_->pop();
        return trace;
    }

    template <>
    void PolynomialFactoryMixed<cpu_BLAS>::UpdateDiagonal(Vector<double>& vec, Matrix<float> &mat)
    {
        for (size_t i = 0; i < ndim_; i++)
        {
            // enforce that density mat (diagonal) remains well-behaved to prevent precision error
            mat(i, i) = mat(i, i) > 1.0f ? 1.0f : mat(i, i);
            mat(i, i) = mat(i, i) < 0.0f ? 0.0f : mat(i, i);
        }
    }


    template<>
    void PolynomialFactoryMixed<cpu_BLAS>::SetDensity(Matrix<double> &Dens) 
    {
        P_diag_ = Dens.get_diagonal();

        for (size_t i = 0; i < ndim_*ndim_; i++)
        {
            P_.data()[i] = (float)Dens.data()[i];
        };

       for (size_t i = 0; i < ndim_; i++)
        {
            P_(i,i) = 0.0;
        } 

    };

    template<>
    void PolynomialFactoryMixed<cpu_BLAS>::GetDensity(Matrix<double> &Dens) 
    {
        for (size_t i = 0; i < ndim_*ndim_; i++)
        {
            Dens.data()[i] = (double)P_.data()[i];
        };

        Dens.set_diagonal(P_diag_);
    };


    #ifdef _CUDA
        #include "poly-gpu.cpp"
    #endif

    template class PolynomialFactoryMixed<cpu_BLAS>;
    } // namespace Mixed
}