#include "poly.hpp"
#ifdef _CUDA
#include "../custom-gpu-kernel/purification_kernels.h"
#endif
namespace Purification
{
#ifdef _CUDA
    using namespace gpuBLAS;
#endif
    using namespace cpuBLAS;

    template <typename T, typename blas_impl>
    PolynomialFactoryPure<T, blas_impl>::PolynomialFactoryPure(const size_t ndim, std::shared_ptr<Run> &blas_rt, std::shared_ptr<Timer> &timer) : 
    PolynomialFactory<blas_impl>{ndim, blas_rt, timer},
    P_(Shape(ndim, ndim))
    {
        cudart_ = blas_rt;

    };

    template <typename T, typename blas_impl>
    PolynomialFactoryPure<T, blas_impl>::~PolynomialFactoryPure(){

    };

    template <typename T, typename blas_impl>
    double PolynomialFactoryPure<T, blas_impl>::GetTraceP()
    {
        traceP_ = 0.0;
        traceP_ = ComputeTrace_(P_);
        return traceP_;
    }

    // compute trace of density matrix
    // use GPU kernels to compute trace w/o pulling the entire matrix back to the CPU
    template <>
    double PolynomialFactoryPure<float, cpu_BLAS>::ComputeTrace_(const Matrix<float> &Matrix)
    {
        double trace = 0.0;
        timer_->push("trace");
        trace = ComputeTrace(*cudart_, Matrix);
        timer_->pop();
        return trace;
    }

    // compute trace of density matrix
    // use GPU kernels to compute trace w/o pulling the entire matrix back to the CPU
    template <>
    double PolynomialFactoryPure<double, cpu_BLAS>::ComputeTrace_(const Matrix<double> &Matrix)
    {
        double trace = 0.0;
        timer_->push("trace");
        trace = ComputeTrace(*cudart_, Matrix);
        timer_->pop();
        return trace;
    }

    template <>
    void PolynomialFactoryPure<float, cpu_BLAS>::UpdateDiagonal(Matrix<float> &mat)
    {
        for (size_t i = 0; i < ndim_; i++)
        {
            // enforce that density mat (diagonal) remains well-behaved to prevent precision error
            mat(i, i) = mat(i, i) > 1.0f ? 1.0f : mat(i, i);
            mat(i, i) = mat(i, i) < 0.0f ? 0.0f : mat(i, i);
        }
    }

    template <>
    void PolynomialFactoryPure<double, cpu_BLAS>::UpdateDiagonal(Matrix<double> &mat)
    {
        for (size_t i = 0; i < ndim_; i++)
        {
            // enforce that density mat (diagonal) remains well-behaved to prevent precision error
            mat(i, i) = mat(i, i) > 1.0f ? 1.0f : mat(i, i);
            mat(i, i) = mat(i, i) < 0.0f ? 0.0f : mat(i, i);
        }
    }

    template <>
    void PolynomialFactoryPure<float, cpu_BLAS>::GetDensity(Matrix<double> &Dens)
    {
        
        for (size_t i = 0; i < ndim_ * ndim_; i++)
        {
            Dens.data()[i] = (double)P_.data()[i];
        }
    };

    template <>
    void PolynomialFactoryPure<double, cpu_BLAS>::GetDensity(Matrix<double> &Dens)
    {
        Dens = std::move(P_);
    };

    template <>
    void PolynomialFactoryPure<float, cpu_BLAS>::SetDensity(Matrix<double> &Dens)
    {
        for (size_t i = 0; i < ndim_ * ndim_; i++)
        {
            P_.data()[i] = (double)Dens.data()[i];
        }
    };

    template <>
    void PolynomialFactoryPure<double, cpu_BLAS>::SetDensity(Matrix<double> &Dens)
    {
        P_ = std::move(Dens);
    };
#ifdef _CUDA
#include "poly-gpu.cpp"
#endif

    template class PolynomialFactoryPure<double, cpu_BLAS>;
    template class PolynomialFactoryPure<float, cpu_BLAS>;

}