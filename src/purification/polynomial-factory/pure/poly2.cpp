#include "poly.hpp"



namespace Purification
{
    using namespace gpuBLAS;
    using namespace cpuBLAS;
    template<typename T, typename blas_impl>
    PolynomialFactory2<T, blas_impl>::PolynomialFactory2(const size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer) : 
    PolynomialFactoryPure<T, blas_impl>{ndim, blas_rt, timer},
    P2_(Shape(ndim, ndim))
    {

    };

    template<typename T, typename blas_impl>
    PolynomialFactory2<T, blas_impl>::~PolynomialFactory2()
    {

    };

    template<typename T, typename blas_impl>
    double PolynomialFactory2<T, blas_impl>::GetPP()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (IsPP_)
        {
            return tracePP_;
        }
        tracePP_ = 0.0;
        // use cudaEvents for timings

        // gemm on GPU introduces noise and causes symmetry breaking - use symm for now (we could also symmetrize)
        this->timer_->push("SYMM");
        SymMatrixMatrixProduct(*(this->cudart_), this->cudart_->left, 1.0, this->P_, this->P_, 0.0, P2_);
        this->timer_->pop();
        this->timer_->push("Update");
        UpdateDiagonal(P2_);
        this->timer_->pop();
        this->timer_->push("Trace");
        tracePP_ = ComputeTrace_(P2_);
            
        this->timer_->pop();
        IsPP_ = true;
        
        return tracePP_;
    }

    //  P=2.0d0*P-P2
    template<typename T, typename blas_impl>
    double PolynomialFactory2<T, blas_impl>:: RaiseOccup2(double alpha)
    {
        // use cudaEvents for timings
        this->timer_->push("Raise Occupancy");

        if (alpha != (double) 1)
        {
            ScaleVector(*(this->cudart_), (T) 2*alpha, this->P_);
            AddVectors(*(this->cudart_), -1.0*alpha*alpha, P2_, this->P_);
        }
        else
        {
            ScaleVector(*(this->cudart_), 2.0, this->P_);
            AddVectors(*(this->cudart_), -1.0, P2_, this->P_);
        }
        
        // get timing
        this->timer_->pop();

        // set new trace
        this->traceP_ = this->ComputeTrace_(this->P_);
        // reset booleans
        IsPP_ = false; 

        return this->traceP_;
    }


    //  P=P2
    template<typename T, typename blas_impl>
    double PolynomialFactory2<T, blas_impl>::LowerOccup2(double alpha)
    {
        // use cudaEvents for timings
        this->timer_->push("Lower Occupancy");
        
        if (alpha != (double) 1.0)
        {   
            double oneminalpha = 1-alpha;
            ScaleVector(*(this->cudart_), (T) 2*alpha*oneminalpha, this->P_);
            Vector<T> diag(this->P_.shape().first);
            GetDiagonal(*(this->cudart_), this->P_, diag);
            Vector<T> unit(diag.size(), 1.0);
            ScaleVector(*(this->cudart_), (T)oneminalpha*oneminalpha, unit);
            AddVectors(*(this->cudart_), 1.0, unit, diag);
            SetDiagonal(*(this->cudart_), diag, this->P_);
            AddVectors(*(this->cudart_), alpha*alpha, P2_, this->P_);
        }
        else
        {
            CopyVectors(*(this->cudart_), P2_, this->P_);
        }
        
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        
        // get timing
        this->timer_->pop();

        // copy over trace of P*P to P
        this->traceP_ = this->ComputeTrace_(this->P_);
        this->IsPP_ = false;

        return this->traceP_;
    }

    template<typename T, typename blas_impl>
    void PolynomialFactory2<T, blas_impl>::Reset()
        {
            IsPP_ = false;
            this->traceP_ = 0;
            tracePP_ = 0;
        };

    template<typename T, typename blas_impl>
    double PolynomialFactory2<T, blas_impl>::FrobeniusP_PP()
    {   
        if (tmp_.size() == 0)
        {
            tmp_ = Matrix<T>(this->P_.shape());
        }
        
        CopyVectors(*(this->cudart_), this->P_, this->tmp_);
        AddVectors(*(this->cudart_), -1, P2_, tmp_);
        
        double norm =  static_cast<double> (FrobeniusNorm(*(this->cudart_), tmp_));
        
        return norm;
    }

    template<typename T, typename blas_impl>
    double PolynomialFactory2<T, blas_impl>::TraceP_PP()
    {   
        return static_cast<double>(ComputeTrace(*(this->cudart_), tmp_));
    }    



    template class PolynomialFactory2<double, cpu_BLAS>;
    template class PolynomialFactory2<float, cpu_BLAS>;
    #ifdef _CUDA
    template class PolynomialFactory2<double, gpu_BLAS>;
    template class PolynomialFactory2<float, gpu_BLAS>;
    #endif
} // namespace Purification
