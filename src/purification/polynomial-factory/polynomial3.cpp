#include "polynomial.hpp"

namespace Purification
{
    
    template<typename T, typename blas_impl>
    PolynomialFactory3<T, blas_impl>::PolynomialFactory3(const size_t ndim, Timer* timer) : 
    PolynomialFactory2<T, blas_impl>(ndim, timer),
    P3_(Shape(ndim, ndim))
    {
    };

    template<typename T, typename blas_impl>
    double PolynomialFactory3<T, blas_impl>::GetP3()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (IsP3_)
        {
            return traceP3_;
        }
        if (!IsPP_)
        {
            traceP3_ = this->GetPP();
        }
        traceP3_ = 0.0;
        // use cudaEvents for timings
        timer_->push("P^3 calculation.");

        SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P_, P2_, 0.0, P3_);
        UpdateDiagonal(P3_);
        traceP3_ = ComputeTrace(P3_);

        // get timing
        timer_->pop();
        //  printf("P*P*P time:  %11.3E [ms]\n",t_data);
        IsP3_ = true;
        return traceP3_;
    }

    template<typename T, typename blas_impl>
    double PolynomialFactory3<T, blas_impl>::McWeeneyUpdate()
    {
        timer_->push("McWeeney Update");
        traceP3_ = this->GetP3();
        CopyVectors(cudart_, P2_,P_);
        ScaleVector(cudart_, 3.0, P_);
        AddVectors(cudart_, -2.0, P3_, P_);

        traceP_ = 3.0*tracePP_ - 2.0 * traceP3_;
        ScaleVector(cudart_, elnum_/traceP_, P_);
        traceP_ = this->GetTraceP();
        IsPP_ = false;
        IsP3_ = false;
        timer_->pop();

        return traceP_;

    }

    template<typename T, typename blas_impl>
    void PolynomialFactory3<T, blas_impl>::Reset()
        {
            IsPP_ = false;
            IsP3_ = false;
            traceP_ = 0;
            tracePP_ = 0;
            traceP3_ = 0;
        };

    template class PolynomialFactory3<double, cpu_BLAS>;
    template class PolynomialFactory3<float, cpu_BLAS>;
    template class PolynomialFactory3<double, gpu_BLAS>;
    template class PolynomialFactory3<float, gpu_BLAS>;    

} // namespace Purification
