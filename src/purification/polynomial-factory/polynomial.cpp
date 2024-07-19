#include "polynomial.hpp"

namespace Purification
{
    template <typename T, typename blas_impl>
    PolynomialFactoryPure<T, blas_impl>::PolynomialFactoryPure(const size_t ndim, Timer *timer) : 
    PolynomialFactory(ndim, timer), 
    P_(Shape(ndim, ndim))
    {
        
    };

    template <typename T, typename blas_impl>
    double PolynomialFactoryPure<T, blas_impl>::GetTraceP()
    {
        traceP_ = 0.0;
        traceP_ = ComputeTrace(cudart_, P_);
        return traceP_;
    }

    // compute trace of density matrix
    // use GPU kernels to compute trace w/o pulling the entire matrix back to the CPU
    template <typename T, typename blas_impl>
    double PolynomialFactoryPure<T, blas_impl>::ComputeTrace(const Matrix<T> &Matrix)
    {
        double trace = 0.0;
        trace = ComputeTrace(cudart_, Matrix);
        return trace;
    }

    template <typename T,>
    void PolynomialFactoryPure<T, gpu_BLAS>::UpdateDiagonal(Matrix<T> &mat)
    {
        mat.copy2device(cudart_);
        Purification_kernel::UpdateDiagonalGPU(n_, mat.gpu_data(), gridSize_);
    }

    template <typename T,>
    void PolynomialFactoryPure<T, cpu_BLAS>::UpdateDiagonal(Matrix<T> &mat)
    {
        for (size_t i = 0; i < ndim_; i++)
        {
            // enforce that density mat (diagonal) remains well-behaved to prevent precision error
            mat(i, i) = mat(i, i) > 1.0f ? 1.0f : mat(i, i);
            mat(i, i) = mat(i, i) < 0.0f ? 0.0f : mat(i, i);
        }
    }

    template<>
    void PolynomialFactoryPure<float, cpu_BLAS>::GetDensity(Matrix<double> &Dens) 
    {
        for (size_t i = 0; i < ndim_*ndim_; i++)
    {
      Dens.data()[i] = (double)P_.data()[i];
    }
    };

    template<>
    void PolynomialFactoryPure<double, cpu_BLAS>::GetDensity(Matrix<double> &Dens) 
    {
        Dens = std::move(P_);
    };

    template<>
    void PolynomialFactoryPure<float, cpu_BLAS>::SetDensity(Matrix<double> &Dens) 
    {
        for (size_t i = 0; i < ndim_*ndim_; i++)
    {
      P_.data()[i] = (double)Dens.data()[i];
    }
    };

    template<>
    void PolynomialFactoryPure<double, cpu_BLAS>::SetDensity(Matrix<double> &Dens) 
    {
        P_ = std::move(Dens);
    };

    template<typename T>
    void PolynomialFactoryPure<T, gpu_BLAS>::GetDensity(Matrix<double> &Dens) 
    {
        CopyVectors(cudart_, P_, Dens);
        Dens.copy2host(cudart_);
    };

    template<typename T>
    void PolynomialFactoryPure<T, gpu_BLAS>::SetDensity(Matrix<double> &Dens) 
    {
        CopyVectors(cudart_, Dens, P_);
    };

    template class PolynomialFactoryPure<double, cpu_BLAS>;
    template class PolynomialFactoryPure<float, cpu_BLAS>;
    template class PolynomialFactoryPure<double, gpu_BLAS>;
    template class PolynomialFactoryPure<float, gpu_BLAS>;
}