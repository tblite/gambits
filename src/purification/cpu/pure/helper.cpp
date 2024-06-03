#include "purifier_cpu.hpp"
#include "../tcgmblas_wrap.hpp"

namespace Purification
{
    

    // compute trace of density mat - before doing that, make sure the diagonal density mat elements are within range
    // use GPU kernels to compute trace w/o pulling the entire mat back to the CPU
    template<typename T>
    void DensityPurifierCPU<T>::UpdateDiagonal(Matrix<T> &mat)
    {
        for (size_t i = 0; i < n_; i++)
        {
            // enforce that density mat (diagonal) remains well-behaved to prevent precision error
            mat(i, i) = mat(i, i) > 1.0f ? 1.0f : mat(i, i);
            mat(i, i) = mat(i, i) < 0.0f ? 0.0f : mat(i, i);
        }

    }


    //  P=2.0d0*P-P2
    template<typename T>
    double DensityPurifierCPU<T>::RaiseOccup2()
    {
        // use cudaEvents for timings
        timer_->push("Raise Occupancy");
       
        cpuBLAS::ScaleVector(2.0, P_);
        cpuBLAS::AddVectors(-1.0, P2_, P_);
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        if (trs4_)
        {
            cpuBLAS::ScaleVector(4.0, P2_);
            cpuBLAS::AddVectors(-4.0, P3_, P2_);
            cpuBLAS::AddVectors(1.0, P4_, P2_);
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
    double DensityPurifierCPU<T>::LowerOccup2()
    {
        // use cudaEvents for timings
        timer_->push("Lower Occupancy");

        cpuBLAS::CopyVectors(P2_, P_);
        // save a multiply in next step, get for next iteration P*P from higher order poynomials
        if (trs4_)
            cpuBLAS::CopyVectors(P4_, P2_);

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
    double DensityPurifierCPU<T>::McWeeneyUpdate(const double nel)
    {
        timer_->push("McWeeney Update");
        traceP3_ = this->GetP3();
        cpuBLAS::CopyVectors(P2_,P_);
        cpuBLAS::ScaleVector(3.0, P_);
        cpuBLAS::AddVectors(-2.0, P3_, P_);

        traceP_ = 3.0*tracePP_ - 2.0 * traceP3_;
        cpuBLAS::ScaleVector(nel/traceP_, P_);
        traceP_ = this->GetTraceP();
        IsPP_ = false;
        IsP3_ = false;
        timer_->pop();

        return traceP_;

    }

    template double DensityPurifierCPU<double>::LowerOccup2();
    template double DensityPurifierCPU<float>::LowerOccup2();
    template double DensityPurifierCPU<double>::RaiseOccup2();
    template double DensityPurifierCPU<float>::RaiseOccup2();
    template double DensityPurifierCPU<double>::McWeeneyUpdate(const double);
    template double DensityPurifierCPU<float>::McWeeneyUpdate(const double);
    template void DensityPurifierCPU<double>::UpdateDiagonal(Matrix<double>&);
    template void DensityPurifierCPU<float>::UpdateDiagonal(Matrix<float>&);

} // namespace Purification