#include "schemes.hpp"
#include "../../utils/context.hpp"

namespace Purification
{
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    // elnum : electron/occupation number to be enforced during canonical purification
    // thr   : convergece threshold
    // maxit : maximum number of iterations
    template<typename blas_impl>
    int McWeeney<blas_impl>::Purify(ContextType* ctx, std::shared_ptr<PolynomialFactory<blas_impl>>& poly, const double elnum)
    {
        this->iter_ += 1;
        double traceP = poly->GetTraceP();

        double errIdemp = 1.e10; // initialize to something large

        int nmatmul = 0;

        // ------ McWeeney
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

            std::cout << traceP << "  " << tracePP << std::endl;
            // --- now Update P
            traceP = poly->McWeeneyUpdate(elnum);
            ip += 1;
            nmatmul = ip;
        }
        poly->Reset();
        return nmatmul;
    }

} // namespace Purification
