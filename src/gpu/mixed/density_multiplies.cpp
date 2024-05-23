#include "purifier_gpu.hpp"
#include "../tcgmblas_wrap.hpp"
#include "../purification_kernels.h"

namespace Purification
{
    //  P=P*P
    double DensityPurifierGPUMixed::GetPP()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (IsPP_)
        {
            return tracePP_;
        }
        tracePP_ = 0.0;
        timer_->push("PP computation");
        tracePP_ = 0.0;

        gpuBLAS::SymMatrixMatrixProduct(cudart_ ,lcu_, 1.0, P_, P_, 0.0, P2_);
        gpuBLAS::Hadamard(cudart_, P_diag_, P_diag_, P2_diag_); 
        Purification_kernel::SymmetrizedON2ScalingProductGPU(n_, P_diag_.gpu_data(), P_.gpu_data(),
        P_diag_.gpu_data(), P_.gpu_data(), P2_diag_.gpu_data(), P2_.gpu_data(), gridSize_);
        // update diagonal
        UpdateDiagonal(P2_diag_, P2_);
        tracePP_ = ComputeTrace(P2_diag_);

        timer_->pop();
        IsPP_ = true;
        
        return tracePP_;
    }

    /////////////////////////////////////////////////////////////////////////////////
    //  P=P*P*P
    double DensityPurifierGPUMixed::GetP3()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (IsP3_)
        {
            return traceP3_;
        }
        if (!IsPP_)
        {
            traceP3_ = this->GetPP();
        }
        traceP3_ = 0.0;
        
        timer_->push("P^3 calculation.");

        gpuBLAS::SymMatrixMatrixProduct(cudart_ ,lcu_, 1.0, P_, P2_, 0.0, P3_);
        gpuBLAS::Hadamard(cudart_, P_diag_, P2_diag_, P3_diag_); 
        Purification_kernel::SymmetrizedON2ScalingProductGPU(n_, P_diag_.gpu_data(), P_.gpu_data(),
        P2_diag_.gpu_data(), P2_.gpu_data(), P3_diag_.gpu_data(), P3_.gpu_data(), gridSize_);
        // update diagonal
        UpdateDiagonal(P3_diag_, P3_);
        traceP3_ = ComputeTrace(P3_diag_); // compute trace (from diagonal)

        // get timing
        timer_->pop();
        IsP3_ = true;
        return traceP3_;
    }

    //  P=P*P*P*P
    double DensityPurifierGPUMixed::GetP4()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (IsP4_)
            return traceP4_;
        if (!IsPP_)
            traceP4_ = this->GetPP();
        traceP4_ = 0.0;
        // use cudaEvents for timings
        timer_->push("P^4 computation");

        
        gpuBLAS::SymMatrixMatrixProduct(cudart_ ,lcu_, 1.0, P2_, P2_, 0.0, P4_);
        gpuBLAS::Hadamard(cudart_, P2_diag_, P2_diag_, P4_diag_);  
        Purification_kernel::SymmetrizedON2ScalingProductGPU(n_, P2_diag_.gpu_data(), P2_.gpu_data(),
            P2_diag_.gpu_data(), P2_.gpu_data(), P4_diag_.gpu_data(), P4_.gpu_data(), gridSize_);
        // update diagonal
        UpdateDiagonal(P4_diag_, P4_);
        traceP4_ = ComputeTrace(P4_diag_);

        // get timing
        timer_->pop();
        IsP4_ = true;
        return traceP4_;
    }

    //  P=F+gam*G
    double DensityPurifierGPUMixed::MixedStepTRS4()
    {
        // if no gamma is present just use current trace to get a new one (should not occur in code)
        if (!IsGamma_)
            gamma_ = this->GetGamma(traceP_);
        // get prefactors
        double t3 = 4.0 - 2.0 * gamma_;
        double t4 = gamma_ - 3.0;

        timer_->push("MixedStep TRS4");  
 
        gpuBLAS::ScaleVector(cudart_, 0.0, P_diag_);
        gpuBLAS::AddVectors(cudart_, gamma_, P2_diag_, P_diag_);
        gpuBLAS::AddVectors(cudart_, t3, P3_diag_, P_diag_);
        gpuBLAS::AddVectors(cudart_, t4, P4_diag_, P_diag_);

        gpuBLAS::ScaleVector(cudart_, 0.0, P_);
        gpuBLAS::AddVectors(cudart_, gamma_, P2_, P_);
        gpuBLAS::AddVectors(cudart_, t3, P3_, P_);
        gpuBLAS::AddVectors(cudart_, t4, P4_, P_);
            

        // get timing
        timer_->pop();

        traceP_ = traceF_ + gamma_ * traceG_; // this should be exactly equal to the target electron number!
        // reset booleans
        IsPP_ = false;
        IsP3_ = false;
        IsP4_ = false;
        IsGamma_ = false;
        return traceP_;
    }

}