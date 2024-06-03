#include "base.hpp"
#include "tcgmblas_wrap.hpp"

namespace Purification
{
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    // elnum : electron/occupation number to be enforced during canonical purification
    // thr   : convergece threshold
    // maxit : maximum number of iterations
    int DensityPurifierBase::PurifyMcWeeney(const double elnum, const double thr, const int maxit)
    {
        if (n_ < 1)
            return 0;

        double traceP = this->GetTraceP();

        double errIdemp = 1.e10; // initialize to something large

        int nmatmul = 0;

        // ------ McWeeney
        // run purification cycles
        for (int ip = 0; ip < maxit; ip++)
        {

            // calculate P*P and its trace
            double tracePP = GetPP();
            // compute idempotency error via trace
            errIdemp = tracePP - traceP;

            // are we converged?
            if ((errIdemp * errIdemp) < thr * thr)
                break;

            std::cout << traceP << "  " << tracePP << std::endl;
            // --- now Update P
            traceP = McWeeneyUpdate(elnum);
            ip += 1;
            nmatmul = ip;
        }
        // ------ end of TC2 purification

        // free memory
        return nmatmul;
    }

} // namespace Purification
