#include "purifier_class.hpp"

namespace Purification
{

    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  4th order trace resetting (TRS4) algorithm according to:
    //  A. M. N. Niklasson, C. J. Tymczak, M. Challacombe, J. Chem. Phys. 118, 8611 (2003).
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  elnum : electron/occupation number to be enforced during canonical purification
    //  thr   : convergece threshold
    //  maxit : maximum number of iterations
    int DensityPurifier::PurifyTrs4(const double elnum, const double thr, const int maxit)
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

    //  P=F+gam*G
    double DensityPurifier::MixedStepTRS4()
    {
        // if no gamma is present just use current trace to get a new one (should not occur in code)
        if (!IsGamma_)
            gamma_ = this->GetGamma(traceP_);
        // get prefactors
        double t3 = 4.0 - 2.0 * gamma_;
        double t4 = gamma_ - 3.0;

        // use cudaEvents for timings
        timer_.push("MixedStep TRS4");
        const float t3_sp = (float)t3;
        const float t4_sp = (float)t4;
        const float gam_sp = (float)gamma_;

        //  P=t3*P3+t4*P4+gam*P2

        if (dogpu_ == PURIFICATION_RUN_CPU)
        {
            if (precision_ == PURIFICATION_PRECISION_FP64 || precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
            {
                cpuBLAS::ScaleVector(0.0, P_fp64_);
                cpuBLAS::AddVectors(gamma_, P2_fp64_, P_fp64_);
                cpuBLAS::AddVectors(t3, P3_fp64_, P_fp64_);
                cpuBLAS::AddVectors(t4, P4_fp64_, P_fp64_);
            } // endif DP CPU

            // single precision CPU
            if (precision_ == PURIFICATION_PRECISION_FP32 || precision_ == PURIFICATION_PRECISION_MIXED)
            {
                cpuBLAS::ScaleVector(0.0, P_fp32_);
                cpuBLAS::AddVectors(gam_sp, P2_fp32_, P_fp32_);
                cpuBLAS::AddVectors(t3_sp, P3_fp32_, P_fp32_);
                cpuBLAS::AddVectors(t4_sp, P4_fp32_, P_fp32_);
            } // endif SP (and mixed)  CPU

            // diagonals for mixed precision
            if (precision_ == PURIFICATION_PRECISION_MIXED)
            {
                cpuBLAS::ScaleVector(0.0, Pdiag_fp64_);
                cpuBLAS::AddVectors(gamma_, P2diag_fp64_, Pdiag_fp64_);
                cpuBLAS::AddVectors(t3, P3diag_fp64_, Pdiag_fp64_);
                cpuBLAS::AddVectors(t4, P4diag_fp64_, Pdiag_fp64_);
            } // mixed

        } // endif CPU

        // GPU
        if (dogpu_ == PURIFICATION_RUN_GPU)
        {

            // GPU (double precision)
            if (precision_ == PURIFICATION_PRECISION_FP64)
            {
                gpuBLAS::ScaleVector(cudart_, 0.0, P_fp64_);
                gpuBLAS::AddVectors(cudart_, gamma_, P2_fp64_, P_fp64_);
                gpuBLAS::AddVectors(cudart_, t3, P3_fp64_, P_fp64_);
                gpuBLAS::AddVectors(cudart_, t4, P4_fp64_, P_fp64_);
            } // endif DP

            // GPU (single or mixed precision)
            if (precision_ == PURIFICATION_PRECISION_FP32 || precision_ == PURIFICATION_PRECISION_MIXED)
            {
                gpuBLAS::ScaleVector(cudart_, 0.0, P_fp32_);
                gpuBLAS::AddVectors(cudart_, gam_sp, P2_fp32_, P_fp32_);
                gpuBLAS::AddVectors(cudart_, t3_sp, P3_fp32_, P_fp32_);
                gpuBLAS::AddVectors(cudart_, t4_sp, P4_fp32_, P_fp32_);
            } // endif SP

            // GPU (mixed diagonal)
            if (precision_ == PURIFICATION_PRECISION_MIXED)
            {
                gpuBLAS::ScaleVector(cudart_, 0.0, Pdiag_fp64_);
                gpuBLAS::AddVectors(cudart_, gamma_, P2diag_fp64_, Pdiag_fp64_);
                gpuBLAS::AddVectors(cudart_, t3, P3diag_fp64_, Pdiag_fp64_);
                gpuBLAS::AddVectors(cudart_, t4, P4diag_fp64_, Pdiag_fp64_);
            } // endif mixed diagonal

        } // endif GPU

        // get timing
        timer_.pop();
        // printf("TRS4 update time:  %11.3E [ms]\n",t_data);

        traceP_ = traceF_ + gamma_ * traceG_; // this should be exactly equal to the target electron number!
        // reset booleans
        IsPP_ = false;
        IsP3_ = false;
        IsP4_ = false;
        IsGamma_ = false;
        return traceP_;
    }

    // get the new gamma values
    double DensityPurifier::GetGamma(const double elnum)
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