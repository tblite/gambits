#include "poly.hpp"



namespace Purification
{
    namespace Mixed{
    using namespace gpuBLAS;

    template<>
    PolynomialFactory2<gpu_BLAS>::PolynomialFactory2(const size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer) : 
    PolynomialFactoryMixed<gpu_BLAS>{ndim, blas_rt, timer},
    P2_(Shape(ndim, ndim)),
    P2_diag_(ndim)
    {
        P2_.allocateGPU(*(this->cudart_));
        P2_diag_.allocateGPU(*(this->cudart_)); 
    };


    template<>
    PolynomialFactory2<gpu_BLAS>::~PolynomialFactory2()
    {
        P2_.deallocateGPU(*(this->cudart_));
        P2_diag_.deallocateGPU(*(this->cudart_)); 
    };

    template<typename blas_impl>
    double PolynomialFactory2<blas_impl>::GetPP()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (IsPP_)
        {
            return tracePP_;
        }

        this->timer_->push("SYMM");
        tracePP_ = 0.0;
        MPSymMatrixMatrixMultiplication(*(this->cudart_),this->P_diag_, this->P_, this->P_diag_, this->P_, P2_diag_, P2_);
        this->timer_->pop();
        this->timer_->push("Update");
        this->UpdateDiagonal(P2_diag_, P2_);
        this->timer_->pop();
        this->timer_->push("Trace");
        tracePP_ = this->ComputeTrace_(P2_diag_);

        this->timer_->pop();
        IsPP_ = true;
        
        return tracePP_;
    }

    //  P=2.0d0*P-P2
    template<typename blas_impl>
    double PolynomialFactory2<blas_impl>:: RaiseOccup2(double alpha)
    {
        // use cudaEvents for timings
        this->timer_->push("Raise Occupancy");

        if (alpha != (double) 1)
        {
            ScaleVector(*(this->cudart_), (float)2*alpha, this->P_);
            ScaleVector(*(this->cudart_), (double) 2*alpha, this->P_diag_);
            AddVectors(*(this->cudart_), (float)-1.0*alpha*alpha, P2_, this->P_);
            AddVectors(*(this->cudart_), (double)-1.0*alpha*alpha, P2_diag_, this->P_diag_);
        }
        else
        {
            ScaleVector(*(this->cudart_), 2.0, this->P_diag_);
            AddVectors(*(this->cudart_), -1.0, P2_diag_, this->P_diag_);
       
            ScaleVector(*(this->cudart_), 2.0, this->P_);
            AddVectors(*(this->cudart_), -1.0, P2_, this->P_);
        }
        
        UpdateDiagonal(this->P_diag_, this->P_);

        // get timing
        this->timer_->pop();

        // set new trace
        this->traceP_ = this->GetTraceP();
        // reset booleans
        IsPP_ = false; 

        return this->traceP_;
    }


    //  P=P2
    template<typename blas_impl>
    double PolynomialFactory2<blas_impl>::LowerOccup2(double alpha)
    {
        // use cudaEvents for timings
        this->timer_->push("Lower Occupancy");

        if (alpha != (double) 1)
        {
            double oneminalpha = 1-alpha;
            ScaleVector(*(this->cudart_), (float) 2*alpha*oneminalpha, this->P_);
            ScaleVector(*(this->cudart_), (double) (2*alpha*oneminalpha), this->P_diag_);
            Vector<double> unit(this->P_diag_.size(), 1.0);
            ScaleVector(*(this->cudart_), (double) oneminalpha*oneminalpha, unit);
            AddVectors(*(this->cudart_), 1.0, unit, this->P_diag_);
            AddVectors(*(this->cudart_), alpha*alpha, P2_diag_, this->P_diag_);
            AddVectors(*(this->cudart_), alpha*alpha, P2_, this->P_);
        }
        else
        {
            CopyVectors(*(this->cudart_) ,P2_diag_, this->P_diag_);
            CopyVectors(*(this->cudart_) ,P2_, this->P_);
        }

        UpdateDiagonal(this->P_diag_, this->P_);
       
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        
        // get timing
        this->timer_->pop();
        // printf("Trace lowering update time:  %11.3E [ms]\n",t_data);

        // copy over trace of P*P to P
        this->traceP_ = this->GetTraceP();

        // reset booleans
        IsPP_ = false;

        return this->traceP_;
    }

    template<typename blas_impl>
    void PolynomialFactory2<blas_impl>::Reset()
    {
        IsPP_ = false;
        this->traceP_ = 0;
        tracePP_ = 0;
    };

    template<typename blas_impl>
    double PolynomialFactory2<blas_impl>::FrobeniusP_PP()
    {   
        if (tmp_.size() == 0)
        {
            tmp_ = Matrix<float>(this->P_.shape());
            tmp_vec_ = Vector<double>(this->P_diag_.size());
        }

        CopyVectors(*(this->cudart_), this->P_diag_, this->tmp_vec_);
        CopyVectors(*(this->cudart_), this->P_, this->tmp_);
        

        AddVectors(*(this->cudart_), -1, P2_diag_, tmp_vec_);
        AddVectors(*(this->cudart_), -1, P2_, tmp_);
        //this->cudart_->synchronize();
        double norm = static_cast<double> (FrobeniusNorm(*(this->cudart_), tmp_)+FrobeniusNorm(*(this->cudart_), tmp_vec_));

        return norm;
    }

    template<typename blas_impl>
    double PolynomialFactory2<blas_impl>::TraceP_PP()
    {   
        return static_cast<double>(ComputeTrace(*(this->cudart_), tmp_vec_));
    }   
    

    
    #ifdef _CUDA
    template class PolynomialFactory2<gpu_BLAS>;
    #endif
    };
} // namespace Purification
