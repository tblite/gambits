#include "poly.hpp"



namespace Purification
{
    namespace Mixed{
    #ifdef _CUDA
    using namespace gpuBLAS;

    template<>
    PolynomialFactory2<gpu_BLAS>::PolynomialFactory2(const size_t ndim, std::shared_ptr<Run>& blas_rt, std::shared_ptr<Timer>& timer) : 
    PolynomialFactoryMixed<gpu_BLAS>{ndim, blas_rt, timer},
    P2_(Shape(ndim, ndim)),
    P2_diag_(ndim)
    {
    };


    template<>
    PolynomialFactory2<gpu_BLAS>::~PolynomialFactory2()
    {

    };
    #endif // _CUDA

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
        tracePP_ = this->ComputeTrace_(P2_diag_);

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
        
        //this->UpdateDiagonal(this->P_diag_, this->P_);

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
            if (unit_.size() == 0)
            {
                unit_ = Vector<double>(this->P_diag_.size(), 1.0);
            }
            
            ScaleVector(*(this->cudart_), (double) oneminalpha*oneminalpha, unit_);
            
            AddVectors(*(this->cudart_), 1.0, unit_, this->P_diag_);
            ScaleVector(*(this->cudart_), (double)(1/(oneminalpha*oneminalpha)),  unit_);
            AddVectors(*(this->cudart_), alpha*alpha, P2_diag_, this->P_diag_);
            AddVectors(*(this->cudart_), alpha*alpha, P2_, this->P_);
        }
        else
        {
            CopyVectors(*(this->cudart_) ,P2_diag_, this->P_diag_);
            CopyVectors(*(this->cudart_) ,P2_, this->P_);
        }

        //this->UpdateDiagonal(this->P_diag_, this->P_);
       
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
        double norm = static_cast<double> (Frobenius_(tmp_)+Frobenius_(tmp_vec_));

        return norm;
    }

    template<typename blas_impl>
    double PolynomialFactory2<blas_impl>::TraceP_PP()
    {   
        return static_cast<double>(this->ComputeTrace_(tmp_vec_));
    }


    #ifdef _CUDA
    template<>
    double PolynomialFactory2<gpu_BLAS>::Frobenius_(const Matrix<float>& off_diag)
    {
         if (grid_msp.size() == 0)
        {
            grid_msp = Vector<float>(cudart_->gridSize(off_diag.size() ,1));
        }
        return static_cast<double> (FrobeniusNorm(*(this->cudart_), off_diag, grid_msp));
    };

    template<>
    double PolynomialFactory2<gpu_BLAS>::Frobenius_(const Vector<double>& diag)
    {
         if (grid_m.size() == 0)
        {
            grid_m = Vector<double>(cudart_->gridSize(diag.size() ,1));
            
        }
        return static_cast<double> (FrobeniusNorm(*(this->cudart_), diag, grid_m));
    };

    template class PolynomialFactory2<gpu_BLAS>;
    #endif
    };
} // namespace Purification
