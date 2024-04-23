#include "base.hpp"

namespace Purification
{

    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  4th order trace resetting (TRS4) algorithm according to:
    //  A. M. N. Niklasson, C. J. Tymczak, M. Challacombe, J. Chem. Phys. 118, 8611 (2003).
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  elnum : electron/occupation number to be enforced during canonical purification
    //  thr   : convergece threshold
    //  maxit : maximum number of iterations
    int DensityPurifierBase::PurifyTrs4(const double elnum, const double thr, const int maxit)
    {
        if (n_ < 1)
            return 0;
        // default values for 4th order polynomial
        const double gmin = 0.0;
        const double gmax = 6.0;

        double traceP = this->GetTraceP();

        double errIdemp = 1.e10; // initialize to something large

        int nmatmul = 0;

        // ------ TRS4 purification start
        // run purification cycles
        for (int ip = 0; ip < maxit; ip += 3) // 3 matrix multiplies per cycle
        {

            // calculate P*P and its trace
            double tracePP = GetPP();
            // compute idempotency error via trace
            errIdemp = tracePP - traceP;
            //      printf("traceP %12.8f, tracePP %12.8f\n",traceP,tracePP); // debug

            // are we converged?
            if ((errIdemp * errIdemp) < thr * thr)
                break;

            // compute gamma for the target occupation 'elnum'
            // also computes higher order indermediates P*P*P and P*P*P*P
            double gam = GetGamma(elnum);

            // printf("traceP %12.8f, tracePP %12.8f, traceP3 %12.8f, traceP4 %12.8f, gamma %12.8f\n",traceP,tracePP,traceP3_,traceP4_,gam); // debug

            // debug printf("gam %12.8f\n",gam);
            //  --- now purify/reset P
            if (gam > gmax) // gamma too high (occupation too low), we need to raise occupation
            {
                traceP = RaiseOccup2();
                //         printf("raise\n");
            }
            else if (gam < gmin) // gamma too low (occupation too high), we need to lower the occupation
            {
                traceP = LowerOccup2();
                //         printf("lower\n");
            }
            else // we are in the  good spot (lower certain, while raising other occupations)
            {
                traceP = MixedStepTRS4();
                //         printf("mixed\n");
            }
            nmatmul = ip;
        }
        // ------ end of TRS4 purification

        // free memory
        return nmatmul;
    }


    // get the new gamma values
    double DensityPurifierBase::GetGamma(const double elnum)
    {
        // in case P*P is not computed yet, do so
        if (!IsPP_)
            tracePP_ = this->GetPP();
        if (!IsP3_)
            traceP3_ = this->GetP3();
        if (!IsP4_)
            traceP4_ = this->GetP4();

        traceF_ = 4.0 * traceP3_ - 3.0 * traceP4_;
        traceG_ = tracePP_ - 2.0 * traceP3_ + traceP4_;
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

}