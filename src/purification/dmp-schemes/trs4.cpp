#include "schemes.hpp"
#include "../../utils/context.hpp"

namespace Purification
{

    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  4th order trace resetting (TRS4) algorithm according to:
    //  A. M. N. Niklasson, C. J. Tymczak, M. Challacombe, J. Chem. Phys. 118, 8611 (2003).
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  elnum : electron/occupation number to be enforced during canonical purification
    //  thr   : convergece threshold
    //  maxit : maximum number of iterations
    template<typename blas_impl>
    int TRS4Niklasson<blas_impl>::Purify(ContextType* ctx, std::shared_ptr<PolynomialFactory<blas_impl>>& poly, const double elnum)
    {
        iter_ += 1;
        // default values for 4th order polynomial
        const double gmin = 0.0;
        const double gmax = 6.0;

        double traceP = poly->GetTraceP();

        double errIdemp = 1.e10; // initialize to something large

        int nmatmul = 0;

        // ------ TRS4 purification start
        // run purification cycles
        for (int ip = 0; ip < ctx->maxiter; ip += 3) // 3 matrix multiplies per cycle
        {

            // calculate P*P and its trace
            double tracePP = poly->GetPP();
            // compute idempotency error via trace
            errIdemp = tracePP - traceP;
            //      printf("traceP %12.8f, tracePP %12.8f\n",traceP,tracePP); // debug

            // are we converged?
            if ((errIdemp * errIdemp) < ctx->thrPP * ctx->thrPP)
                break;

            // compute gamma for the target occupation 'elnum'
            // also computes higher order indermediates P*P*P and P*P*P*P
            double gam = poly->GetGamma(elnum);


            //  --- now purify/reset P
            if (gam > gmax) // gamma too high (occupation too low), we need to raise occupation
            {
                traceP = poly->RaiseOccup2();
            }
            else if (gam < gmin) // gamma too low (occupation too high), we need to lower the occupation
            {
                traceP = poly->LowerOccup2();
            }
            else // we are in the  good spot (lower certain, while raising other occupations)
            {
                traceP = poly->MixedStepTRS4(elnum);
            }
            nmatmul = ip;
        }
        // ------ end of TRS4 purification
        poly->Reset();
        // free memory
        return nmatmul;
    }

    template class TRS4Niklasson<cpuBLAS::cpu_BLAS>;
#ifdef _CUDA
    template class TRS4Niklasson<gpuBLAS::gpu_BLAS>;
#endif
}