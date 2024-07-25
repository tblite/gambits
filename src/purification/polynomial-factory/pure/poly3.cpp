#include "poly.hpp"

namespace Purification
{
    using namespace cpuBLAS;
    #ifdef _CUDA
        using namespace gpuBLAS;
    #endif

    template<typename T, typename blas_impl>
    PolynomialFactory3<T, blas_impl>::PolynomialFactory3(const size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer) : 
    PolynomialFactory2<T, blas_impl>(ndim,  blas_rt ,timer),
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
        if (!this->IsPP_)
        {
            traceP3_ = this->GetPP();
        }
        traceP3_ = 0.0;
        // use cudaEvents for timings
        this->timer_->push("P^3 calculation.");

        SymMatrixMatrixProduct(*(this->cudart_), this->cudart_->left, 1.0, this->P_, this->P2_, 0.0, P3_);
        UpdateDiagonal(P3_);
        traceP3_ = ComputeTrace_(P3_);

        // get timing
        this->timer_->pop();
        //  printf("P*P*P time:  %11.3E [ms]\n",t_data);
        IsP3_ = true;
        return traceP3_;
    }

    template<typename T, typename blas_impl>
    double PolynomialFactory3<T, blas_impl>::McWeeneyUpdate(const double elnum)
    {
        this->timer_->push("McWeeney Update");
        traceP3_ = this->GetP3();
        CopyVectors(*(this->cudart_), this->P2_,this->P_);
        ScaleVector(*(this->cudart_), 3.0, this->P_);
        AddVectors(*(this->cudart_), -2.0, P3_, this->P_);

        this->traceP_ = 3.0*this->tracePP_ - 2.0 * traceP3_;
        ScaleVector(*(this->cudart_), elnum/this->traceP_, this->P_);
        this->traceP_ = this->GetTraceP();
        this->IsPP_ = false;
        IsP3_ = false;
        this->timer_->pop();

        return this->traceP_;

    }

    template<typename T, typename blas_impl>
    void PolynomialFactory3<T, blas_impl>::Reset()
        {
            this->IsPP_ = false;
            IsP3_ = false;
            this->traceP_ = 0;
            this->tracePP_ = 0;
            traceP3_ = 0;
        };

    template class PolynomialFactory3<double, cpu_BLAS>;
    template class PolynomialFactory3<float, cpu_BLAS>;
    #ifdef _CUDA
    template class PolynomialFactory3<double, gpu_BLAS>;
    template class PolynomialFactory3<float, gpu_BLAS>;    
    #endif
} // namespace Purification
