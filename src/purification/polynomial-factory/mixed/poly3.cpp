#include "poly.hpp"

namespace Purification
{
    namespace Mixed
    {
    #ifdef _CUDA
        using namespace gpuBLAS;
    #endif

    template<typename blas_impl>
    PolynomialFactory3<blas_impl>::PolynomialFactory3(const size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer) : 
    PolynomialFactory2<blas_impl>(ndim,  blas_rt ,timer),
    P3_(Shape(ndim, ndim)),
    P3_diag_(ndim)
    {
    };

    template<typename blas_impl>
    double PolynomialFactory3<blas_impl>::GetP3()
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
        MPSymMatrixMatrixMultiplication(*(this->cudart_),this->P_diag_, this->P_, this->P2_diag_, this->P2_, this->P3_diag_, this->P3_);
        this->UpdateDiagonal(P3_diag_, P3_);
        traceP3_ = this->ComputeTrace_(P3_diag_);

        // get timing
        this->timer_->pop();
        //  printf("P*P*P time:  %11.3E [ms]\n",t_data);
        IsP3_ = true;
        return traceP3_;
    }

    template<typename blas_impl>
    double PolynomialFactory3<blas_impl>::McWeeneyUpdate(const double elnum)
    {
        this->timer_->push("McWeeney Update");
        traceP3_ = this->GetP3();
        CopyVectors(*(this->cudart_), this->P2_diag_,this->P_diag_);
        ScaleVector(*(this->cudart_), 3.0, this->P_diag_);
        AddVectors(*(this->cudart_), -2.0, P3_diag_, this->P_diag_);

        CopyVectors(*(this->cudart_), this->P2_,this->P_);
        ScaleVector(*(this->cudart_), 3.0, this->P_);
        AddVectors(*(this->cudart_), -2.0, P3_, this->P_);

        this->traceP_ = 3.0*this->tracePP_ - 2.0 * traceP3_;
        ScaleVector(*(this->cudart_), elnum/this->traceP_, this->P_);
        ScaleVector(*(this->cudart_), elnum/this->traceP_, this->P_diag_);
        this->traceP_ = this->GetTraceP();
        this->IsPP_ = false;
        IsP3_ = false;
        this->timer_->pop();

        return this->traceP_;

    }

    template<typename blas_impl>
    void PolynomialFactory3<blas_impl>::Reset()
        {
            this->IsPP_ = false;
            IsP3_ = false;
            this->traceP_ = 0;
            this->tracePP_ = 0;
            traceP3_ = 0;
        };

    #ifdef _CUDA
    template class PolynomialFactory3<gpu_BLAS>;
    #endif
    }
} // namespace Purification
