#include "purifier_gpu.hpp"
#include "../tcgmblas_wrap.hpp"
#include "../purification_kernels.h"

namespace Purification
{
    //  P=P*P
    template<typename T>
    double DensityPurifierGPU<T>::GetPP()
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
        gpuBLAS::SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P_, P_, 0.0, P2_);
        timer_->pop();
        timer_->push("Update");
        UpdateDiagonal(P2_);
        timer_->pop();
        timer_->push("Trace");
        tracePP_ = ComputeTrace(P2_);
            
        timer_->pop();
        //  printf("P*P time:  %11.3E [ms]\n",t_data);
        IsPP_ = true;
        
        return tracePP_;
    }

    /////////////////////////////////////////////////////////////////////////////////
    //  P=P*P*P
    template<typename T>
    double DensityPurifierGPU<T>::GetP3()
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
        // use cudaEvents for timings
        timer_->push("P^3 calculation.");

        gpuBLAS::SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P_, P2_, 0.0, P3_);
        UpdateDiagonal(P3_);
        traceP3_ = ComputeTrace(P3_);

        // get timing
        timer_->pop();
        //  printf("P*P*P time:  %11.3E [ms]\n",t_data);
        IsP3_ = true;
        return traceP3_;
    }

    //  P=P*P*P*P
    template<typename T>
    double DensityPurifierGPU<T>::GetP4()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (IsP4_)
            return traceP4_;
        if (!IsPP_)
            traceP4_ = this->GetPP();
        traceP4_ = 0.0;
        // use cudaEvents for timings
        timer_->push("P^4 computation");

        
        // gemm on GPU introduces noise and causes symmetry breaking - use symm for now (we could also symmetrize)
        gpuBLAS::SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P2_, P2_, 0.0, P4_);
        UpdateDiagonal(P4_);
        traceP4_ = ComputeTrace(P4_);
    

        // get timing
        timer_->pop();
        //  printf("P*P*P time:  %11.3E [ms]\n",t_data);
        IsP4_ = true;
        return traceP4_;
    }

    //  P=F+gam*G
    template<>
    double DensityPurifierGPU<double>::MixedStepTRS4()
    {
        // if no gamma is present just use current trace to get a new one (should not occur in code)
        if (!IsGamma_)
            gamma_ = this->GetGamma(traceP_);
        // get prefactors
        double t3 = 4.0 - 2.0 * gamma_;
        double t4 = gamma_ - 3.0;

        // use cudaEvents for timings
        timer_->push("MixedStep TRS4");  
 
        gpuBLAS::ScaleVector(cudart_, 0.0, P_);
        gpuBLAS::AddVectors(cudart_, gamma_, P2_, P_);
        gpuBLAS::AddVectors(cudart_, t3, P3_, P_);
        gpuBLAS::AddVectors(cudart_, t4, P4_, P_);
            

        // get timing
        timer_->pop();
        // printf("TRS4 update time:  %11.3E [ms]\n",t_data);

        traceP_ = traceF_ + gamma_ * traceG_; // this should be exactly equal to the target electron number!
        // reset booleans
        IsPP_ = false;
        IsP3_ = false;
        IsP4_ = false;
        IsGamma_ = false;
        return traceP_;
    }

    template<>
    double DensityPurifierGPU<float>::MixedStepTRS4()
    {
        // if no gamma is present just use current trace to get a new one (should not occur in code)
        if (!IsGamma_)
            gamma_ = this->GetGamma(traceP_);
        // get prefactors
        double t3 = 4.0 - 2.0 * gamma_;
        double t4 = gamma_ - 3.0;

        // use cudaEvents for timings
        timer_->push("MixedStep TRS4");
        const float t3_sp = (float)t3;
        const float t4_sp = (float)t4;
        const float gam_sp = (float)gamma_;       
 
        gpuBLAS::ScaleVector(cudart_, 0.0, P_);
        gpuBLAS::AddVectors(cudart_, gam_sp, P2_, P_);
        gpuBLAS::AddVectors(cudart_, t3_sp, P3_, P_);
        gpuBLAS::AddVectors(cudart_, t4_sp, P4_, P_);
            

        // get timing
        timer_->pop();
        // printf("TRS4 update time:  %11.3E [ms]\n",t_data);

        traceP_ = traceF_ + gamma_ * traceG_; // this should be exactly equal to the target electron number!
        // reset booleans
        IsPP_ = false;
        IsP3_ = false;
        IsP4_ = false;
        IsGamma_ = false;
        return traceP_;
    }

    
    template double DensityPurifierGPU<double>::GetPP();
    template double DensityPurifierGPU<float>::GetPP();
    template double DensityPurifierGPU<double>::GetP3();
    template double DensityPurifierGPU<float>::GetP3();
    template double DensityPurifierGPU<double>::GetP4();
    template double DensityPurifierGPU<float>::GetP4();

}