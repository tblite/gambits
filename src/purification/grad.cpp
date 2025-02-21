#include "base.hpp"

namespace Purification
{
    template<typename blas_impl>
    void DensityPurifier<blas_impl>::GetGrad(const double* F, const double *D, double* WD)
    {
        X_ = this->trafo_->GetCoefficients();
        cpuBLAS::CopyVectors(F_.size(), F, F_.data());

        cpuBLAS::CopyVectors(D_.size(), D, D_.data());
        Matrix<double> WDens(F_.shape(), WD, false);
        if (tmp_grad_.size() == 0)
            tmp_grad_ = Matrix<double>(D_.shape());
        
        cpuBLAS::MatrixMatrixProduct(F_, D_, tmp_grad_);
        cpuBLAS::MatrixMatrixProduct(n_, n_, n_, X_, X_, D_.data(), 1.0, 0.0, "N", "T");
        cpuBLAS::MatrixMatrixProduct(D_, tmp_grad_, WDens);
    }

template void DensityPurifier<cpuBLAS::cpu_BLAS>::GetGrad(const double* F, const double *D, double* WD);
#ifdef _CUDA
    //void DensityPurifierBase<gpu_BLAS>::GetEnergyWeightedDensity(Matrix<double>& Fock, Matrix<double>& Dens, Matrix<double>& WDens)
    //{
        //Matrix<double> tmp(Dens.shape());
        //std::shared_ptr<CudaRuntime> cudart = std::dynamic_pointer_cast<CudaRuntime>(blas_rt_);
        //gpuBLAS::MatrixMatrixProduct(*cudart, Fock, Dens, tmp);
        //gpuBLAS::MatrixMatrixProduct(*cudart, X_, X_, Dens, 1.0, 0.0, "N", "T");
        //gpuBLAS::MatrixMatrixProduct(*cudart, Dens, tmp, WDens);
    //}
    

    template void DensityPurifier<gpuBLAS::gpu_BLAS>::GetGrad(const double* F, const double *D, double* WD);
#endif
} // namespace Purification
