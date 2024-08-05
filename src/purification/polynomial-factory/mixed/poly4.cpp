#include "poly.hpp"

namespace Purification
{
    namespace Mixed
    {
    #ifdef _CUDA
        using namespace gpuBLAS;
    #endif
    template<typename blas_impl>
    PolynomialFactory4<blas_impl>::PolynomialFactory4(const size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer) : 
    PolynomialFactory3<blas_impl>(ndim, blas_rt, timer),
    P4_(Shape(ndim, ndim)),
    P4_diag_(ndim)
    {
    };

    template<typename blas_impl>
    double PolynomialFactory4<blas_impl>::GetGamma(const double elnum)
    {
        // in case P*P is not computed yet, do so
        if (!this->IsPP_)
            this->tracePP_ = this->GetPP();
        if (!this->IsP3_)
            this->traceP3_ = this->GetP3();
        if (!this->IsP4_)
            this->traceP4_ = this->GetP4();

        traceF_ = 4.0 * this->traceP3_ - 3.0 * this->traceP4_;
        traceG_ = this->tracePP_ - 2.0 * this->traceP3_ + this->traceP4_;
        double epsilon = 1.0e-12;
        if (traceG_ < 0.0)
        {
            traceG_ -= 1.0e-12;
        }

        // --- compute gamma
        gamma_ = (elnum - traceF_) / (traceG_ + epsilon);
        IsGamma_ = true;

        return gamma_;
    }

     //  P=P*P*P*P
    template<typename blas_impl>
    double PolynomialFactory4<blas_impl>::GetP4()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (this->IsP4_)
            return this->traceP4_;
        if (!this->IsPP_)
            this->traceP4_ = this->GetPP();
        this->traceP4_ = 0.0;
        // use cudaEvents for timings
        this->timer_->push("P^4 computation");

        MPSymMatrixMatrixMultiplication(*(this->cudart_),this->P2_diag_, this->P2_, this->P2_diag_, this->P2_, P4_diag_, P4_);
        this->UpdateDiagonal(P4_diag_, P4_);
        this->traceP4_ = this->ComputeTrace_(P4_diag_);
    

        // get timing
        this->timer_->pop();
        this->IsP4_ = true;
        return this->traceP4_;
    }

    template<typename blas_impl>
    void PolynomialFactory4<blas_impl>::Reset()
        {
            this->IsPP_ = false;
            this->IsP3_ = false;
            this->IsP4_ = false;
            this->traceP_ = 0;
            this->tracePP_ = 0;
            this->traceP3_ = 0;
            this->traceP4_ = 0;
            IsGamma_ = false;
            gamma_ = 0;
            traceF_ = 0;
            traceG_ = 0;
        };


    //  P=2.0d0*P-P2
    template<typename blas_impl>
    double PolynomialFactory4<blas_impl>:: RaiseOccup2(double alpha)
    {
        // use cudaEvents for timings
        this->timer_->push("Raise Occupancy");

        ScaleVector(*(this->cudart_), 2.0, this->P_diag_);
        AddVectors(*(this->cudart_), -1.0, this->P2_diag_, this->P_diag_);
       
        ScaleVector(*(this->cudart_), 2.0, this->P_);
        AddVectors(*(this->cudart_), -1.0, this->P2_, this->P_);

        ScaleVector(*(this->cudart_), 4.0, this->P2_diag_);
        AddVectors(*(this->cudart_), -4.0, this->P3_diag_, this->P2_diag_);
        AddVectors(*(this->cudart_), 1.0, P4_diag_, this->P2_diag_);


        ScaleVector(*(this->cudart_), 4.0, this->P2_);
        AddVectors(*(this->cudart_), -4.0, this->P3_, this->P2_);
        AddVectors(*(this->cudart_), 1.0, P4_, this->P2_);

        // get timing
        this->timer_->pop();

        // set new trace
        this->traceP_ = 2.0 * this->traceP_ - this->tracePP_;
        // reset booleans
        this->IsPP_ = false; 

        return this->traceP_;
    }

    //  P=P2
    template<typename blas_impl>
    double PolynomialFactory4<blas_impl>::LowerOccup2(double alpha )
    {
        // use cudaEvents for timings
        this->timer_->push("Lower Occupancy");
        CopyVectors(*(this->cudart_) ,this->P2_diag_, this->P_diag_);
        CopyVectors(*(this->cudart_) ,this->P2_, this->P_);
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        CopyVectors(*(this->cudart_), P4_diag_, this->P2_diag_);
        CopyVectors(*(this->cudart_), P4_, this->P2_);
        // get timing
        this->timer_->pop();
        // printf("Trace lowering update time:  %11.3E [ms]\n",t_data);

        // copy over trace of P*P to P
        this->traceP_ = this->tracePP_;

        // reset booleans
        this->IsPP_ = false;

        return this->traceP_;
    }

    template<typename blas_impl>
    double  PolynomialFactory4<blas_impl>::MixedStepTRS4(const double elnum)
    {
        // if no gamma is present just use current trace to get a new one (should not occur in code)
        if (!IsGamma_)
            gamma_ = this->GetGamma(elnum);
        // get prefactors
        double t3 = 4.0 - 2.0 * gamma_;
        double t4 = gamma_ - 3.0;

        // use cudaEvents for timings
        this->timer_->push("MixedStep TRS4");

        ScaleVector(*(this->cudart_), 0.0, this->P_diag_);
        AddVectors(*(this->cudart_), gamma_, this->P2_diag_, this->P_diag_);
        AddVectors(*(this->cudart_), t3, this->P3_diag_, this->P_diag_);
        AddVectors(*(this->cudart_), t4, P4_diag_, this->P_diag_);  
 
        ScaleVector(*(this->cudart_), 0.0, this->P_);
        AddVectors(*(this->cudart_), gamma_, this->P2_, this->P_);
        AddVectors(*(this->cudart_), t3, this->P3_, this->P_);
        AddVectors(*(this->cudart_), t4, P4_, this->P_);
            

        // get timing
        this->timer_->pop();
        // printf("TRS4 update time:  %11.3E [ms]\n",t_data);

        this->traceP_ = traceF_ + gamma_ * traceG_; // this should be exactly equal to the target electron number!
        // reset booleans
        this->IsPP_ = false;
        this->IsP3_ = false;
        this->IsP4_ = false;
        IsGamma_ = false;
        return this->traceP_;
    }

    #ifdef _CUDA
    template class PolynomialFactory4<gpu_BLAS>;
    #endif
    }
} // namespace Purification