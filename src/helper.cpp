#include "purifier_class.hpp"
#include "tcgmblas_wrap.hpp"
#include "purification_kernels.h"

namespace Purification
{
    void DensityPurifier::Fp32toFp64(const bool realloc_intermediates)
    {
        // already at double precision
        if (precision_ == PURIFICATION_PRECISION_FP64 || precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
            return;
        // use cudaEvents for timings
        GPUTimer timer_;
        timer_.push("Casting from FP32 to FP64");

        // free memory first and copy memory from device to host
        if (dogpu_ == PURIFICATION_RUN_GPU)
        {
            P_fp32_.copy2host(cudart_);
        }
        P_fp64_.copy2host(cudart_);
        for (size_t i = 0; i < n2_; i++)
            P_fp64_.data()[i] = (double)P_fp32_.data()[i];
        P_fp64_.symmetrize();

        // if we got the density passed in from device copy it over

        // if we need to reallocate intermediates in double precision
        if (realloc_intermediates)
        {
            Shape s(n_, n_);
            P2_fp32_ = Matrix<float>(s);
            if (purification_type_ == PURIFICATION_TYPE_TRS4)
            {
                P3_fp32_ = Matrix<float>(s);
                P4_fp32_ = Matrix<float>(s);
            }
        }
        // get timing
        timer_.pop();
        float t_data = timer_.get("Casting from FP32 to FP64");

        // switch to doulbe precision
        precision_ = PURIFICATION_PRECISION_FP64;

        IsPP_ = false; // just in case the 2nd order polynomials were called last and we "have" PP
        IsP3_ = false;
        IsP4_ = false;
        IsGamma_ = false;
        traceP_ = tracePP_ = traceP3_ = traceP4_ = traceF_ = traceG_ = gamma_ = 0.0;
        printf("Casted from single to double precision in:  %11.3E [ms]\n", t_data);
    }

    // compute trace of density mat - before doing that, make sure the diagonal density mat elements are within range
    // use GPU kernels to compute trace w/o pulling the entire mat back to the CPU
    void DensityPurifier::UpdateDiagonal(Matrix<double> &mat)
    {
        if (dogpu_ == PURIFICATION_RUN_GPU)
        {
            mat.copy2device(cudart_);
            Purification_kernel::UpdateDiagonalGPU(n_, mat.gpu_data(), gridSize_);
        }
        if (dogpu_ == PURIFICATION_RUN_CPU)
        {
            for (size_t i = 0, ii = 0; i < n_; i++, ii += (n_ + 1))
            {
                // enforce that density mat (diagonal) remains well-behaved to prevent precision error
                mat(i, i) = mat(i, i) > 1.0 ? 1.0 : mat(i, i);
                mat(i, i) = mat(i, i) < 0.0 ? 0.0 : mat(i, i);
            }
        }
    }

    void DensityPurifier::UpdateDiagonal(Vector<double> &diag, Matrix<float> &mat)
    {
        if (dogpu_ == PURIFICATION_RUN_GPU)
        {
            diag.copy2device(cudart_);
            mat.copy2device(cudart_);
            Purification_kernel::UpdateDiagonalMixedGPU(n_, diag.gpu_data(), mat.gpu_data(), gridSize_);
        }
        if (dogpu_ == PURIFICATION_RUN_CPU)
        {
            for (size_t i = 0; i < n_; i++)
            {
                // enforce that density mat (diagonal) remains well-behaved to prevent precision error
                diag[i] = diag[i] > 1.0 ? 1.0 : diag[i];
                diag[i] = diag[i] < 0.0 ? 0.0 : diag[i];
            }
        }
    }

    void DensityPurifier::UpdateDiagonal(Matrix<float> &mat)
    {
        if (dogpu_ == PURIFICATION_RUN_GPU)
        {
            mat.copy2device(cudart_);
            Purification_kernel::UpdateDiagonalGPU(n_, mat.gpu_data(), gridSize_);
        }
        if (dogpu_ == PURIFICATION_RUN_CPU)
        {
            for (size_t i = 0; i < n_; i++)
            {
                // enforce that density mat (diagonal) remains well-behaved to prevent precision error
                mat(i, i) = mat(i, i) > 1.0f ? 1.0f : mat(i, i);
                mat(i, i) = mat(i, i) < 0.0f ? 0.0f : mat(i, i);
            }
        }
    }
    template <typename T>
    void Raise2(T &P, T &P2, T &P3, T &P4, bool trs4, CudaRuntime& cudart)
    {

        gpuBLAS::ScaleVector(cudart, 2.0, P);
        gpuBLAS::AddVectors(cudart, -1.0, P2, P);
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        if (trs4)
        {
            gpuBLAS::ScaleVector(cudart, 4.0, P2);
            gpuBLAS::AddVectors(cudart, -4.0, P3, P2);
            gpuBLAS::AddVectors(cudart, 1.0, P4, P2);
        }
    }

    template <typename T>
    void Raise2(T &P, T &P2, T &P3, T &P4, bool trs4)
    {
        
        cpuBLAS::ScaleVector(2.0, P);
        cpuBLAS::AddVectors(-1.0, P2, P);
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        if (trs4)
        {
            cpuBLAS::ScaleVector(4.0, P2);
            cpuBLAS::AddVectors(-4.0, P3, P2);
            cpuBLAS::AddVectors(1.0, P4, P2);
        }
        
    }

    //  P=2.0d0*P-P2
    double DensityPurifier::RaiseOccup2()
    {
        // use cudaEvents for timings
        timer_.push("Raise Occupancy");
        bool trs4 = (purification_type_ == PURIFICATION_TYPE_TRS4);
        if (dogpu_ == PURIFICATION_RUN_CPU)
        {
            if (precision_ == PURIFICATION_PRECISION_FP64 || precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
                Raise2<Matrix<double>>(P_fp64_,P2_fp64_,P3_fp64_,P4_fp64_,trs4,cudart_);   
            if (precision_ == PURIFICATION_PRECISION_FP32 || precision_ == PURIFICATION_PRECISION_MIXED)
                Raise2<Matrix<float>>(P_fp32_,P2_fp32_,P3_fp32_,P4_fp32_,trs4,cudart_);
            if (precision_ == PURIFICATION_PRECISION_MIXED)
                Raise2<Vector<double>>(Pdiag_fp64_, P2diag_fp64_,P3diag_fp64_, P4diag_fp64_,trs4,cudart_);
        } // endif CPU

        // GPU
        if (dogpu_ == PURIFICATION_RUN_GPU)
        {
            // GPU (double precision)
            if (precision_ == PURIFICATION_PRECISION_FP64 || precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
                Raise2<Matrix<double>>(P_fp64_,P2_fp64_,P3_fp64_,P4_fp64_,trs4,cudart_);   
            // single precision CP
            if (precision_ == PURIFICATION_PRECISION_FP32 || precision_ == PURIFICATION_PRECISION_MIXED)
                Raise2<Matrix<float>>(P_fp32_,P2_fp32_,P3_fp32_,P4_fp32_,trs4,cudart_);
            // diagonals for mixed (always done on CPU)
            if (precision_ == PURIFICATION_PRECISION_MIXED)
                Raise2<Vector<double>>(Pdiag_fp64_, P2diag_fp64_,P3diag_fp64_, P4diag_fp64_,trs4,cudart_);
        } // endif GPU

        // get timing
        timer_.pop();
        // printf("Trace raising update time:  %11.3E [ms]\n",t_data);

        // set new trace
        traceP_ = 2.0 * traceP_ - tracePP_;
        // reset booleans
        IsPP_ = false;
        // save something for next step
        if ((purification_type_ == PURIFICATION_TYPE_TRS4) && IsP3_ && IsP4_)
        {
            tracePP_ = 4.0 * tracePP_ - 4.0 * traceP3_ + traceP4_;
            IsPP_ = true;
        }
        IsP3_ = false;
        IsP4_ = false;
        IsGamma_ = false;

        return traceP_;
    }

    template <typename T>
    void Lower2(T &P, T &P2, T &P3, T &P4, bool trs4)
    {

        cpuBLAS::CopyVectors(P2, P);
        if (trs4)
            cpuBLAS::CopyVectors(P4, P2);
    }

    template <typename T>
    void Lower2(T &P, T &P2, T &P3, T &P4, bool trs4, CudaRuntime& cudart)
    {

        gpuBLAS::CopyVectors(cudart, P2, P);
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        if (trs4)
            gpuBLAS::CopyVectors(cudart, P4, P2);
        
    }


    //  P=P2
    double DensityPurifier::LowerOccup2()
    {
        // use cudaEvents for timings
        timer_.push("Lower Occupancy");
        bool trs4 = (purification_type_ == PURIFICATION_TYPE_TRS4);
        if (dogpu_ == PURIFICATION_RUN_CPU)
        {
            if (precision_ == PURIFICATION_PRECISION_FP64 || precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
                Lower2<Matrix<double>>(P_fp64_,P2_fp64_,P3_fp64_,P4_fp64_,trs4);   
            if (precision_ == PURIFICATION_PRECISION_FP32 || precision_ == PURIFICATION_PRECISION_MIXED)
                Lower2<Matrix<float>>(P_fp32_,P2_fp32_,P3_fp32_,P4_fp32_,trs4);
            if (precision_ == PURIFICATION_PRECISION_MIXED)
                Lower2<Vector<double>>(Pdiag_fp64_, P2diag_fp64_,P3diag_fp64_, P4diag_fp64_,trs4);

        } // endif CPU

        // GPU
        if (dogpu_ == PURIFICATION_RUN_GPU)
        {
            // GPU (double precision)
            if (precision_ == PURIFICATION_PRECISION_FP64 || precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
                Lower2<Matrix<double>>(P_fp64_,P2_fp64_,P3_fp64_,P4_fp64_,trs4,cudart_);   
            // single precision CP
            if (precision_ == PURIFICATION_PRECISION_FP32 || precision_ == PURIFICATION_PRECISION_MIXED)
                Lower2<Matrix<float>>(P_fp32_,P2_fp32_,P3_fp32_,P4_fp32_,trs4,cudart_);
            // diagonals for mixed (always done on CPU)
            if (precision_ == PURIFICATION_PRECISION_MIXED)
                Lower2<Vector<double>>(Pdiag_fp64_, P2diag_fp64_,P3diag_fp64_, P4diag_fp64_,trs4,cudart_);
        } // endif GPU

        // get timing
        timer_.pop();
        // printf("Trace lowering update time:  %11.3E [ms]\n",t_data);

        // copy over trace of P*P to P
        traceP_ = tracePP_;

        // reset booleans
        IsPP_ = false;
        if ((purification_type_ == PURIFICATION_TYPE_TRS4) && IsP4_)
        { // save a matrix multiply
            tracePP_ = traceP4_;
            IsPP_ = true;
        }
        IsP3_ = false;
        IsP4_ = false;
        IsGamma_ = false;

        return traceP_;
    }

} // namespace Purification