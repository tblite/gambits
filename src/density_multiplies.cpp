#include "purifier_class.hpp"
#include "tcgmblas_wrap.hpp"
#include "purification_kernels.h"

namespace Purification
{
    //  P=P*P
    double DensityPurifier::GetPP()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (IsPP_)
        {
            return tracePP_;
        }
        tracePP_ = 0.0;
        // use cudaEvents for timings
        timer_.push("PP computation");

        tracePP_ = 0.0;

        if (dogpu_ == PURIFICATION_RUN_CPU)
        {
            if (precision_ == PURIFICATION_PRECISION_FP64)
            {
                cpuBLAS::SymMatrixMatrixProduct(l_, 1.0, P_fp64_, P_fp64_, 0.0, P2_fp64_);
                UpdateDiagonal(P2_fp64_);
                tracePP_ = ComputeTrace(P2_fp64_);
            } // endif DP CPU

            // single precision CPU
            if (precision_ == PURIFICATION_PRECISION_FP32)
            {
                cpuBLAS::SymMatrixMatrixProduct(l_, 1.0, P_fp32_, P_fp32_, 0.0, P2_fp32_);
                UpdateDiagonal(P2_fp32_);
                tracePP_ = ComputeTrace(P2_fp32_);
            } // endif SP CPU

            // mixed precision on CPU
            if (precision_ == PURIFICATION_PRECISION_MIXED)
            {
                for (size_t i = 0; i < n_; i++)
                {
                    P2diag_fp64_[i] = Pdiag_fp64_[i] * Pdiag_fp64_[i]; // diagonal * diagonal
                }
                cpuBLAS::SymMatrixMatrixProduct(l_, 1.0, P_fp32_, P_fp32_, 0.0, P2_fp32_); // off-diagonal * off-diagonal
                //previously done via loop over column saxpy, will change to symv routine intstead
                for (size_t i = 0; i < n_; i++)
                {
                    cpuBLAS::AddVectors(n_, 2.0 * (float)Pdiag_fp64_[i], &(P_fp32_.data()[i * n_]), 1, &(P2_fp32_.data()[i * n_]), 1); // diagonal * off-diagonal
                }
               
                P2_fp32_.symmetrize();
                for (size_t i = 0; i < n_; i++)
                {
                    // add SP diagonal to DP diagonal and zero afterwards
                    P2diag_fp64_[i] += (double)P2_fp32_(i , i);
                    P2_fp32_(i , i) = 0.0; //
                }
                UpdateDiagonal(P2diag_fp64_, P2_fp32_);
                tracePP_ = ComputeTrace(P2diag_fp64_); // compute trace (from diagonal)
                // TCTensor::PrintMatFloat(n_,n_, h_P2_fp32_,"P*P"); //DEBUG
            } // endif mixed precision CPU

            // approximate O(N^2) scaling purification
            if (precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
            {
                cpuBLAS::ScaleVector(0.0, P2_fp64_);
                for (size_t i = 0; i < n_; i++)
                    P2_fp64_(i,i) -= P_fp64_(i, i) * P_fp64_(i, i); // to avoid double counting in next step
                for (size_t i = 0, ii = 0; i < n_; i++, ii += (n_ + 1))
                    cpuBLAS::AddVectors(n_, 2.0 * P_fp64_(i,i), &(P_fp64_.data()[i * n_]), 1, &(P2_fp64_.data()[i * n_]), 1); // diagonal * off-diagonal
                UpdateDiagonal(P2_fp64_);
                tracePP_ = ComputeTrace(P2_fp64_);
            }

        } // endif CPU

        // GPU
        if (dogpu_ == PURIFICATION_RUN_GPU)
        {

            // GPU (double precision)
            if (precision_ == PURIFICATION_PRECISION_FP64)
            {
                // gemm on GPU introduces noise and causes symmetry breaking - use symm for now (we could also symmetrize)
                gpuBLAS::SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P_fp64_, P_fp64_, 0.0, P2_fp64_);
                UpdateDiagonal(P2_fp64_);
                tracePP_ = ComputeTrace(P2_fp64_);
            } // endif DP

            // GPU (single precision)
            if (precision_ == PURIFICATION_PRECISION_FP32)
            {
                gpuBLAS::SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P_fp32_, P_fp32_, 0.0, P2_fp32_);
                UpdateDiagonal(P2_fp32_);
                tracePP_ = ComputeTrace(P2_fp32_);
            } // endif SP

            // mixed precision on GPU
            if (precision_ == PURIFICATION_PRECISION_MIXED)
            {   
                
                gpuBLAS::SymMatrixMatrixProduct(cudart_ ,lcu_, 1.0, P_fp32_, P_fp32_, 0.0, P2_fp32_); 
                printf("Failing after this one?");
                Purification_kernel::SymmetrizedON2ScalingProductGPU(n_, Pdiag_fp64_.gpu_data(), P_fp32_.gpu_data(),
                 Pdiag_fp64_.gpu_data(), P_fp32_.gpu_data(), P2diag_fp64_.gpu_data(), P2_fp32_.gpu_data(), gridSize_);
                // update diagonal
                UpdateDiagonal(P2diag_fp64_, P2_fp32_);
                tracePP_ = ComputeTrace(P2diag_fp64_); // compute trace (from diagonal)
            }                                            // endif mixed precision CPU

        } // endif GPU

        // get timing
        timer_.pop();
        //  printf("P*P time:  %11.3E [ms]\n",t_data);
        IsPP_ = true;
        return tracePP_;
    }

    /////////////////////////////////////////////////////////////////////////////////
    //  P=P*P*P
    double DensityPurifier::GetP3()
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
        timer_.push("P^3 calculation.");

        if (dogpu_ == PURIFICATION_RUN_CPU)
        {
            if (precision_ == PURIFICATION_PRECISION_FP64)
            {
                cpuBLAS::SymMatrixMatrixProduct(l_, 1.0, P_fp64_, P2_fp64_, 0.0, P3_fp64_);
                UpdateDiagonal(P3_fp64_);
                traceP3_ = ComputeTrace(P3_fp64_);
            } // endif DP CPU

            // single precision CPU
            if (precision_ == PURIFICATION_PRECISION_FP32)
            {
                cpuBLAS::SymMatrixMatrixProduct(l_, 1.0, P_fp32_, P2_fp32_, 0.0, P3_fp32_);
                UpdateDiagonal(P3_fp32_);
                traceP3_ = ComputeTrace(P3_fp32_);
            } // endif SP CPU

            // mixed precision on CPU
            if (precision_ == PURIFICATION_PRECISION_MIXED)
            {
                for (size_t i = 0; i < n_; i++)
                {
                    P3diag_fp64_[i] = Pdiag_fp64_[i] * P2diag_fp64_[i]; // diagonal * diagonal
                }
                cpuBLAS::SymMatrixMatrixProduct(l_, 1.0, P_fp32_, P2_fp32_, 0.0, P3_fp32_);
                for (size_t i = 0; i < n_; i++)
                {
                    cpuBLAS::AddVectors(n_, (float)Pdiag_fp64_[i], &(P2_fp32_.data()[i * n_]), 1, &(P3_fp32_.data()[i * n_]), 1); // diagonal * off-diagonal
                }
                for (size_t i = 0; i < n_; i++)
                {
                    cpuBLAS::AddVectors(n_, (float)P2diag_fp64_[i], &(P_fp32_.data()[i * n_]), 1, &(P3_fp32_.data()[i * n_]), 1); // diagonal * off-diagonal
                }
                P3_fp32_.symmetrize();
                for (size_t i = 0; i < n_; i++)
                {
                    // add SP diagonal to DP diagonal and zero afterwards
                    P3diag_fp64_[i] += (double)P3_fp32_(i, i);
                    P3_fp32_(i, i)= 0.0; //
                }
                UpdateDiagonal(P3diag_fp64_, P3_fp32_);
                traceP3_ = ComputeTrace(P3diag_fp64_); // compute trace from diagonal
            }                                            // endif mixed precision CPU

            // approximate O(N^2) scaling purification
            if (precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
            {
                cpuBLAS::ScaleVector(0.0, P3_fp64_);
                for (size_t i = 0; i < n_; i++)
                    P3_fp64_(i,i) -= (P_fp64_(i, i) * P2_fp64_(i,i)); // to avoid double counting in next step
                for (size_t i = 0 ;i < n_; i++)
                {
                    cpuBLAS::AddVectors(n_, P_fp64_(i,i), &(P2_fp64_.data()[i * n_]), 1, &(P3_fp64_.data()[i * n_]), 1); // diagonal * off-diagonal
                }
                for (size_t i = 0, ii = 0; i < n_; i++, ii += (n_ + 1))
                {
                    cpuBLAS::AddVectors(n_, P2_fp64_(i,i), &(P_fp64_.data()[i * n_]), 1, &(P3_fp64_.data()[i * n_]), 1);
                }
                UpdateDiagonal(P3_fp64_);
                traceP3_ = ComputeTrace(P3_fp64_);
            }

        } // endif CPU

        // GPU
        if (dogpu_ == PURIFICATION_RUN_GPU)
        {
            // GPU (double precision)
            if (precision_ == PURIFICATION_PRECISION_FP64)
            {
                // gemm on GPU introduces noise and causes symmetry breaking - use symm for now (we could also symmetrize)
                gpuBLAS::SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P_fp64_, P2_fp64_, 0.0, P3_fp64_);
                UpdateDiagonal(P3_fp64_);
                traceP3_ = ComputeTrace(P3_fp64_);
            } // endif DP

            // GPU (single precision)
            if (precision_ == PURIFICATION_PRECISION_FP32)
            {
                gpuBLAS::SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P_fp32_, P2_fp32_, 0.0, P3_fp32_);
                UpdateDiagonal(P3_fp32_);
                traceP3_ = ComputeTrace(P3_fp32_);
            } // endif SP

            // mixed precision on GPU
            if (precision_ == PURIFICATION_PRECISION_MIXED)
            {
                gpuBLAS::SymMatrixMatrixProduct(cudart_ ,lcu_, 1.0, P_fp32_, P2_fp32_, 0.0, P3_fp32_); 
                Purification_kernel::SymmetrizedON2ScalingProductGPU(n_, Pdiag_fp64_.gpu_data(), P_fp32_.gpu_data(),
                 P2diag_fp64_.gpu_data(), P2_fp32_.gpu_data(), P3diag_fp64_.gpu_data(), P3_fp32_.gpu_data(), gridSize_);
                // update diagonal
                UpdateDiagonal(P3diag_fp64_, P3_fp32_);
                traceP3_ = ComputeTrace(P3diag_fp64_); // compute trace (from diagonal)
            }                                        

        } // endif GPU

        // get timing
        timer_.pop();
        //  printf("P*P*P time:  %11.3E [ms]\n",t_data);
        IsP3_ = true;
        return traceP3_;
    }

    //  P=P*P*P*P
    double DensityPurifier::GetP4()
    {
        // did we compute P*P already (or did we have a Lowering update?)
        if (IsP4_)
            return traceP4_;
        if (!IsPP_)
            traceP4_ = this->GetPP();
        traceP4_ = 0.0;
        // use cudaEvents for timings
        timer_.push("P^4 computation");

        if (dogpu_ == PURIFICATION_RUN_CPU)
        {   
             if (precision_ == PURIFICATION_PRECISION_FP64)
            {
                cpuBLAS::SymMatrixMatrixProduct(l_, 1.0, P2_fp64_, P2_fp64_, 0.0, P4_fp64_);
                UpdateDiagonal(P4_fp64_);
                traceP4_ = ComputeTrace(P4_fp64_);
            } // endif DP CPU

            // single precision CPU
            if (precision_ == PURIFICATION_PRECISION_FP32)
            {
                cpuBLAS::SymMatrixMatrixProduct(l_, 1.0, P2_fp32_, P2_fp32_, 0.0, P4_fp32_);
                UpdateDiagonal(P4_fp32_);
                traceP3_ = ComputeTrace(P4_fp32_);
            } // endif SP CPU

            // mixed precision on CPU
            if (precision_ == PURIFICATION_PRECISION_MIXED)
            {
                for (size_t i = 0; i < n_; i++)
                {
                    P4diag_fp64_[i] = P2diag_fp64_[i] * P2diag_fp64_[i]; // diagonal * diagonal
                }
                cpuBLAS::SymMatrixMatrixProduct(l_, 1.0, P2_fp32_, P2_fp32_, 0.0, P4_fp32_);
                for (size_t i = 0; i < n_; i++)
                {
                    cpuBLAS::AddVectors(n_, 2.0*(float)P2diag_fp64_[i], &(P2_fp32_.data()[i * n_]), 1, &(P4_fp32_.data()[i * n_]), 1); // diagonal * off-diagonal
                }
     
                P4_fp32_.symmetrize();
                for (size_t i = 0; i < n_; i++)
                {
                    // add SP diagonal to DP diagonal and zero afterwards
                    P4diag_fp64_[i] += (double)P4_fp32_(i, i);
                    P4_fp32_(i, i)= 0.0; //
                }
                UpdateDiagonal(P4diag_fp64_, P4_fp32_);
                traceP4_ = ComputeTrace(P4diag_fp64_); // compute trace from diagonal
            }                                            // endif mixed precision CPU

            // approximate O(N^2) scaling purification
            if (precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
            {
                cpuBLAS::ScaleVector(0.0, P4_fp64_);
                for (size_t i = 0; i < n_; i++)
                    P4_fp64_(i,i) -= (P2_fp64_(i, i) * P2_fp64_(i,i)); // to avoid double counting in next step
                for (size_t i = 0 ;i < n_; i++)
                {
                    cpuBLAS::AddVectors(n_, 2.0 * P2_fp64_(i,i), &(P2_fp64_.data()[i * n_]), 1, &(P3_fp64_.data()[i * n_]), 1); // diagonal * off-diagonal
                }
                UpdateDiagonal(P4_fp64_);
                traceP4_ = ComputeTrace(P4_fp64_);
            }
                                // endif mixed precision CPU
        } // endif CPU

        if (dogpu_ == PURIFICATION_RUN_GPU)
        {
            // GPU (double precision)
            if (precision_ == PURIFICATION_PRECISION_FP64)
            {
                // gemm on GPU introduces noise and causes symmetry breaking - use symm for now (we could also symmetrize)
                gpuBLAS::SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P2_fp64_, P2_fp64_, 0.0, P4_fp64_);
                UpdateDiagonal(P4_fp64_);
                traceP4_ = ComputeTrace(P4_fp64_);
            } // endif DP

            // GPU (single precision)
            if (precision_ == PURIFICATION_PRECISION_FP32)
            {
                gpuBLAS::SymMatrixMatrixProduct(cudart_, lcu_, 1.0, P2_fp32_, P2_fp32_, 0.0, P4_fp32_);
                UpdateDiagonal(P4_fp32_);
                traceP4_ = ComputeTrace(P4_fp32_);
            } // endif SP

            // mixed precision on GPU
            if (precision_ == PURIFICATION_PRECISION_MIXED)
            {
                gpuBLAS::SymMatrixMatrixProduct(cudart_ ,lcu_, 1.0, P2_fp32_, P2_fp32_, 0.0, P4_fp32_); 
                Purification_kernel::SymmetrizedON2ScalingProductGPU(n_, P2diag_fp64_.gpu_data(), P2_fp32_.gpu_data(),
                 P2diag_fp64_.gpu_data(), P2_fp32_.gpu_data(), P4diag_fp64_.gpu_data(), P4_fp32_.gpu_data(), gridSize_);
                // update diagonal
                UpdateDiagonal(P4diag_fp64_, P4_fp32_);
                traceP4_ = ComputeTrace(P4diag_fp64_); // compute trace (from diagonal)
            }                                        

        } // endif GPU

        // get timing
        timer_.pop();
        //  printf("P*P*P time:  %11.3E [ms]\n",t_data);
        IsP4_ = true;
        return traceP4_;
    }
}