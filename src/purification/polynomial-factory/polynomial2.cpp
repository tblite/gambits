#include "polynomial.hpp"

namespace Purification
{
    template<typename T, typename blas_impl>
    PolynomialFactory2<T, blas_impl>::PolynomialFactory2(const size_t ndim, Timer* timer) : 
    PolynomialFactoryPure<T, blas_impl>(ndim, timer),
    P2_(Shape(ndim, ndim))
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
       

        tracePP_ = 0.0;

        // gemm on GPU introduces noise and causes symmetry breaking - use symm for now (we could also symmetrize)
        //P_.print(); 
        timer_->push("SYMM");
        SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P_, P_, 0.0, P2_);
        timer_->pop();
        timer_->push("Update");
        UpdateDiagonal(P2_);
        timer_->pop();
        timer_->push("Trace");
        tracePP_ = ComputeTrace(P2_);
            
        timer_->pop();
        IsPP_ = true;
        
        return tracePP_;
    }

    //  P=2.0d0*P-P2
    template<typename T, typename blas_impl>
    double PolynomialFactory2<T, blas_impl>:: RaiseOccup2()
    {
        // use cudaEvents for timings
        timer_->push("Raise Occupancy");
       
        ScaleVector(cudart_, 2.0, P_);
        AddVectors(cudart_, -1.0, P2_, P_);

        // get timing
        timer_->pop();

        // set new trace
        traceP_ = 2.0 * traceP_ - tracePP_;
        // reset booleans
        IsPP_ = false; 

        return traceP_;
    }


    //  P=P2
    template<typename T, typename blas_impl>
    double PolynomialFactory2<T, blas_impl>::LowerOccup2()
    {
        // use cudaEvents for timings
        timer_->push("Lower Occupancy");

        CopyVectors(cudart_ ,P2_, P_);
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        
        // get timing
        timer_->pop();
        // printf("Trace lowering update time:  %11.3E [ms]\n",t_data);

        // copy over trace of P*P to P
        traceP_ = tracePP_;

        // reset booleans
        IsPP_ = false;

        return traceP_;
    }

    template<typename T, typename blas_impl>
    void PolynomialFactory2<T, blas_impl>::Reset()
        {
            IsPP_ = false;
            traceP_ = 0;
            tracePP_ = 0;
        };
    

    template class PolynomialFactory2<double, cpu_BLAS>;
    template class PolynomialFactory2<float, cpu_BLAS>;
    template class PolynomialFactory2<double, gpu_BLAS>;
    template class PolynomialFactory2<float, gpu_BLAS>;
} // namespace Purification
