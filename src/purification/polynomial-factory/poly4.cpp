#include "polynomial.hpp"

namespace Purification
{
    template<typename T, typename blas_impl>
    PolynomialFactory4<T, blas_impl>::PolynomialFactory4(const size_t ndim, Timer* timer) : 
    PolynomialFactory3<T, blas_impl>(ndim, timer),
    P4_(Shape(ndim, ndim))
    {
    };

    template<typename T, typename blas_impl>
    double PolynomialFactory4<T, blas_impl>::GetGamma()
    {
        // in case P*P is not computed yet, do so
        if (!IsPP_)
            tracePP_ = this->GetPP();
        if (!IsP3_)
            traceP3_ = this->GetP3();
        if (!IsP4_)
            traceP4_ = this->GetP4();

        traceF_ = 4.0 * traceP3_ - 3.0 * traceP4_;
        traceG_ = tracePP_ - 2.0 * traceP3_ + traceP4_;
        double epsilon = 1.0e-12;
        if (traceG_ < 0.0)
        {
            traceG_ -= 1.0e-12;
        }

        // --- compute gamma
        gamma_ = (elnum_ - traceF_) / (traceG_ + epsilon);
        IsGamma_ = true;

        return gamma_;
    }

     //  P=P*P*P*P
    template<typename T, typename blas_impl>
    double PolynomialFactory4<T, blas_impl>::GetP4()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (IsP4_)
            return traceP4_;
        if (!IsPP_)
            traceP4_ = this->GetPP();
        traceP4_ = 0.0;
        // use cudaEvents for timings
        timer_->push("P^4 computation");

        
        // gemm on GPU introduces noise and causes symmetry breaking - use symm for now (we could also symmetrize)
        SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P2_, P2_, 0.0, P4_);
        UpdateDiagonal(P4_);
        traceP4_ = ComputeTrace(P4_);
    

        // get timing
        timer_->pop();
        //  printf("P*P*P time:  %11.3E [ms]\n",t_data);
        IsP4_ = true;
        return traceP4_;
    }

    template<typename T, typename blas_impl>
    void PolynomialFactory4<T, blas_impl>::Reset()
        {
            IsPP_ = false;
            IsP3_ = false;
            IsP4_ = false;
            traceP_ = 0;
            tracePP_ = 0;
            traceP3_ = 0;
            traceP4_ = 0;
            IsGamma_ = false;
            gamma_ = 0;
            traceF_ = 0;
            traceG_ = 0;
        };

    template class PolynomialFactory4<double, cpu_BLAS>;
    template class PolynomialFactory4<float, cpu_BLAS>;
    template class PolynomialFactory4<double, gpu_BLAS>;
    template class PolynomialFactory4<float, gpu_BLAS>;    

} // namespace Purification