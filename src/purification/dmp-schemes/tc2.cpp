#include "schemes.hpp"
#include "../../utils/context.hpp"

namespace Purification
{
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  2nd order trace correcting (TC2) algorithm according to:
    //  A. M. N. Niklasson, Phys. Rev. B 66, 155115 (2002).
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  elnum : electron/occupation number to be enforced during canonical purification
    //  ctx->thrPP   : convergece thre_eshold
    //  ctx->maxiter : maximum number of iterations
    template<typename blas_impl>
    int SP2Niklasson<blas_impl>::Purify(ContextType* ctx, std::shared_ptr<PolynomialFactory<blas_impl>>& poly, const double elnum)
    {
        this->iter_ += 1;
        double traceP = poly->GetTraceP();

        double errIdemp = 1.e10; // initialize to something large

        int nmatmul = 0;
        if constexpr (!std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value)
        {
            if (poly->mp_rt_)   
                poly->mp_rt_->fast_mode = true; // enable mixed precision for GPU BLAS
        }
        
        // ------ TC2
        // run purification cycles
        for (int ip = 0; ip < ctx->maxiter; ip++)
        {

            // calculate P*P and its trace
            double tracePP = poly->GetPP();
            // compute idempotency error via trace
            errIdemp = tracePP - traceP;
            // are we converged?
            
            if ((errIdemp * errIdemp) < ctx->thrPP * ctx->thrPP)
                break;
            if  constexpr (!std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value)
            {
                if (abs(errIdemp) < 1.0 && poly->mp_rt_)
                {
                    poly->mp_rt_->fast_mode = false;
                }
            }
            
            // --- now purify/reset P
            if (traceP < elnum)
            {
                traceP = poly->RaiseOccup2();
            }
            else
            {
                traceP = poly->LowerOccup2();
            }
            nmatmul = ip;
        }
        // ------ end of TC2 purification
        poly->Reset();
        return nmatmul;
    }

    template<typename blas_impl>
    int SP2NiklassonAccelerated<blas_impl>::Purify(ContextType* ctx, std::shared_ptr<PolynomialFactory<blas_impl>>& poly, const double elnum)
    {
        
        gap_ = guess_->GetGap();
        double alpha = 1.0, x1 = 1.0, x2 = 0;
        timer_->push("Get Bonds");
        if (this->iter_ > 1)
        {
            this->EigenvalueBounds();
            x1 = (guess_->GetFMax()-homo_out)/gap_;
            x2 = (guess_->GetFMax() -lumo_out)/gap_;
        }
        timer_->pop();
        double errIdemp = 1.e10; // initialize to something large
        if constexpr (!std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value)
        {
            if (poly->mp_rt_)   
                poly->mp_rt_->fast_mode = true; // enable mixed precision for GPU BLAS
        }
        int nmatmul = 0;
        double traceP = poly->GetTraceP();
        
        // ------ TC2
        // run purification cycles
        for (int ip = 0; ip < ctx->maxiter; ip++)
        {
            this->iter_ += 1;
            // calculate P*P and its trace
        
            double tracePP = poly->GetPP();
            errIdemp = traceP -tracePP;
            if ((errIdemp * errIdemp) < ctx->thrPP * ctx->thrPP)
                break;
            if  constexpr (!std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value)
            {
                if (abs(errIdemp) < 1.0 && poly->mp_rt_)
                {
                    poly->mp_rt_->fast_mode = false;
                }
            }
            // --- now purify/reset P
            if (traceP < elnum)
            {   
                p_.push_back(false);
                alpha = 2/((1+x1));
                accel_.push_back(alpha);
                traceP = poly->RaiseOccup2(alpha);
                x1 = alpha* x1;
                x1 = 2*x1 -x1*x1;
                x2 = alpha* x2;
                x2 = 2*x2-x2*x2;   
            }
            else
            {   
                p_.push_back(true);
                alpha = 2 / (2-x2);
                accel_.push_back(alpha);
                traceP = poly->LowerOccup2(alpha);
                x1 = (1-alpha)+alpha*x1;
                x1 = x1*x1;
                x2 = (1-alpha)+alpha*x2;
                x2 = x2*x2;
            }
            timer_->push("Compute Frobenius");
            frob_.push_back(poly->FrobeniusP_PP());
            timer_->pop();
            timer_->push("Compute Trace");
            traces_.push_back(poly->TraceP_PP());
            timer_->pop();
            nmatmul = ip;
        }
        // ------ end of TC2 purification
        poly->Reset();
        return nmatmul;
    }
    
    template<typename blas_impl>
    void SP2NiklassonAccelerated<blas_impl>::EigenvalueBounds()
    {
        double x1 = 1, x2 = 1, x3 = 0, x4 = 0;
        
        double trace_i, frob_i;
        gap_ = guess_->GetGap();

        for (int i = frob_.size()-1 ; i >= 0 ; i--)
        {   
            if (frob_[i] < gamma_ - (gamma_ * gamma_))
            {
            frob_i = frob_[i];
            trace_i = traces_[i];
            double y1 = 0.5*(1-std::sqrt(1-4*frob_i*frob_i/trace_i));
            double y2 = 0.5*(1-std::sqrt(1-4*frob_i));
            double y3 = 0.5*(1+std::sqrt(1-4*frob_i));
            double y4 = 0.5*(1+std::sqrt(1-4*frob_i*frob_i/trace_i));
            for (int j = i; j >= 0; j--)
            {
                double accel_j = accel_[j];
                if (p_[j])
                {
                    y1 = std::sqrt(y1);
                    y2 = std::sqrt(y2);
                    y3 = std::sqrt(y3);
                    y4 = std::sqrt(y4);
                    y1 = (y1 -1 + accel_j) / accel_j;
                    y2 = (y2 -1 + accel_j) / accel_j;
                    y3 = (y3 -1 + accel_j) / accel_j;
                    y4 = (y4 -1 + accel_j) / accel_j;
                }
                else
                {
                    y1 = 1 - std::sqrt(1-y1);
                    y2 = 1 - std::sqrt(1-y2);
                    y3 = 1 - std::sqrt(1-y3);
                    y4 = 1 - std::sqrt(1-y4);
                    y1 = (y1) / accel_j;
                    y2 = (y2) / accel_j;
                    y3 = (y3) / accel_j;
                    y4 = (y4) / accel_j;
                };
            }
            
            x1 = std::min(x1, y1);
            x2 = std::min(x2, y2);
            x3 = std::max(x3, y3);
            x4 = std::max(x4, y4);
            }
            
        }
        homo_out = guess_->GetFMax() - gap_ * x4;
        homo_in = guess_->GetFMax() - gap_ * x3;
        lumo_in = guess_->GetFMax() - gap_ * x2;
        lumo_out = guess_->GetFMax() - gap_ * x1;  
        
    }

    template class SP2NiklassonAccelerated<cpuBLAS::cpu_BLAS>;
    template class SP2Niklasson<cpuBLAS::cpu_BLAS>;
#ifdef _CUDA
    template class SP2NiklassonAccelerated<gpuBLAS::gpu_BLAS>;
    template class SP2Niklasson<gpuBLAS::gpu_BLAS>;
#endif

} // namespace Purification
