#include "schemes.hpp"

namespace Purification
{
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  2nd order trace correcting (TC2) algorithm according to:
    //  A. M. N. Niklasson, Phys. Rev. B 66, 155115 (2002).
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  elnum : electron/occupation number to be enforced during canonical purification
    //  ctx->thrPP   : convergece thre_eshold
    //  ctx->maxiter : maximum number of iterations
    int SP2Niklasson::Purify(Context* ctx, std::shared_ptr<PolynomialFactory>& poly, const double elnum)
    {
        iter_ += 1;
        double traceP = poly->GetTraceP();

        double errIdemp = 1.e10; // initialize to something large

        int nmatmul = 0;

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

    int SP2NiklassonAccelerated::Purify(Context* ctx, std::shared_ptr<PolynomialFactory>& poly, const double elnum)
    {
        iter_ += 1;
        this->EigenvalueBounds();
        double x1 = (guess_->fmax_-homo_out)/gap_;
        double x2 = (guess_->fmax_-lumo_out)/gap_;
        double alpha = 0;

        double traceP = poly->GetTraceP();

        double errIdemp = 1.e10; // initialize to something large

        int nmatmul = 0;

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

            // --- now purify/reset P
            if (traceP < elnum)
            {   
                p_.push_back(true);
                alpha = 2 / (2-x2);
                accel_.push_back(alpha);
                traceP = poly->RaiseOccup2(alpha);
                x1 = (1-alpha)+alpha*x1;
                x1 = x1*x1;
                x2 = (1-alpha)+alpha*x2;
                x2 = x2*x2;
            }
            else
            {   
                p_.push_back(false);
                alpha = 2/((1+x1));
                accel_.push_back(alpha);
                traceP = poly->LowerOccup2(alpha);
                x1 = alpha* x1;
                x1 = 2*x1 -x1*x1;
                x2 = alpha* x2;
                x2 = 2*x2-x2*x2;
            }
            
            frob_.push_back();
            traces_.push_back();
            nmatmul = ip;
        }
        // ------ end of TC2 purification
        poly->Reset();
        return nmatmul;
    }

    void SP2NiklassonAccelerated::EigenvalueBounds()
    {
        int i = iter_;
        double x1 = 1, x2 = 1, x3 = 0, x4 = 0;
        double frob_i = frob_[i];
        double trace_i = traces_[i];
        gap_ = guess_->fmax_ - guess_->fmin_;
        while (frob_i < gamma_ - gamma_**2 && i >= 0)
        {   
            double y1 = 0.5*(1-std::sqrt(1-4*frob_i*frob_i/trace_i));
            double y2 = 0.5*(1-std::sqrt(1-4*frob_i));
            double y3 = 0.5*(1+std::sqrt(1-4*frob_i));
            double y4 = 0.5*(1+std::sqrt(1-4*frob_i*frob_i/trace_i));
            for (int j = i; i >= 0; j--)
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
            i -= 1;
            
        }
        double tmp = 
        homo_out = guess_->fmax_ - gap_ * x4;
        homo_in = guess_->fmax_ - gap_ * x3;
        lumo_in = guess_->fmax_ - gap_ * x2;
        lumo_out = guess_->fmax_ - gap_ * x1;  
        
    }

} // namespace Purification
