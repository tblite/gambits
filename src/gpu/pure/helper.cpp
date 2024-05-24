#include "purifier_gpu.hpp"
#include "../tcgmblas_wrap.hpp"
#include "../purification_kernels.h"

namespace Purification
{
    

    // compute trace of density mat - before doing that, make sure the diagonal density mat elements are within range
    // use GPU kernels to compute trace w/o pulling the entire mat back to the CPU
    template<typename T>
    void DensityPurifierGPU<T>::UpdateDiagonal(Matrix<T> &mat)
    {
        mat.copy2device(cudart_);
        Purification_kernel::UpdateDiagonalGPU(n_, mat.gpu_data(), gridSize_);

    }


    //  P=2.0d0*P-P2
    template<typename T>
    double DensityPurifierGPU<T>::RaiseOccup2()
    {
        // use cudaEvents for timings
        timer_->push("Raise Occupancy");
       
        gpuBLAS::ScaleVector(cudart_, 2.0, P_);
        gpuBLAS::AddVectors(cudart_, -1.0, P2_, P_);
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        if (trs4_)
        {
            gpuBLAS::ScaleVector(cudart_, 4.0, P2_);
            gpuBLAS::AddVectors(cudart_, -4.0, P3_, P2_);
            gpuBLAS::AddVectors(cudart_, 1.0, P4_, P2_);
        }

        // get timing
        timer_->pop();
        // printf("Trace raising update time:  %11.3E [ms]\n",t_data);

        // set new trace
        traceP_ = 2.0 * traceP_ - tracePP_;
        // reset booleans
        IsPP_ = false;
        // save something for next step
        if (trs4_ && IsP3_ && IsP4_)
        {
            tracePP_ = 4.0 * tracePP_ - 4.0 * traceP3_ + traceP4_;
            IsPP_ = true;
        }
        IsP3_ = false;
        IsP4_ = false;
        IsGamma_ = false;

        return traceP_;
    }


    //  P=P2
    template<typename T>
    double DensityPurifierGPU<T>::LowerOccup2()
    {
        // use cudaEvents for timings
        timer_->push("Lower Occupancy");

        gpuBLAS::CopyVectors(cudart_, P2_, P_);
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        if (trs4_)
            gpuBLAS::CopyVectors(cudart_, P4_, P2_);

        // get timing
        timer_->pop();
        // printf("Trace lowering update time:  %11.3E [ms]\n",t_data);

        // copy over trace of P*P to P
        traceP_ = tracePP_;

        // reset booleans
        IsPP_ = false;
        if (trs4_ && IsP4_)
        { // save a matrix multiply
            tracePP_ = traceP4_;
            IsPP_ = true;
        }
        IsP3_ = false;
        IsP4_ = false;
        IsGamma_ = false;

        return traceP_;
    }

    template<typename T>
    double DensityPurifierGPU<T>::McWeeneyUpdate(const double nel)
    {
        timer_->push("McWeeney Update");
        traceP3_ = this->GetP3();

        gpuBLAS::CopyVectors(cudart_, P2_, P_);
        gpuBLAS::ScaleVector(cudart_, 3.0, P_);
        gpuBLAS::AddVectors(cudart_, -2.0, P3_, P_);

        traceP_ = 3.0*tracePP_ - 2.0 * traceP3_;
        gpuBLAS::ScaleVector(cudart_, nel/traceP_, P_);
        traceP_ = nel;
        IsPP_ = false;
        IsP3_ = false;
        timer_->pop();

        return traceP_;

    }

    template double DensityPurifierGPU<double>::LowerOccup2();
    template double DensityPurifierGPU<float>::LowerOccup2();
    template double DensityPurifierGPU<double>::RaiseOccup2();
    template double DensityPurifierGPU<float>::RaiseOccup2();
    template double DensityPurifierGPU<double>::McWeeneyUpdate(const double);
    template double DensityPurifierGPU<float>::McWeeneyUpdate(const double);
    template void DensityPurifierGPU<double>::UpdateDiagonal(Matrix<double>&);
    template void DensityPurifierGPU<float>::UpdateDiagonal(Matrix<float>&);

} // namespace Purification