#include "base.hpp"

namespace Purification
{
    
    void DensityPurifierBase::GetEnergyWeightedDensity(const double* Fock, double* Dens, double* WDens)
    {   

        X_ = this->trafo_->GetCoefficients();
        cpuBLAS::MatrixMatrixProduct(n_, n_, n_, Fock, Dens, F_.data());
        cpuBLAS::MatrixMatrixProduct(n_, n_, n_, X_.data(), X_.data(), D_.data(), 1.0, 0.0, "N", "T");
        cpuBLAS::MatrixMatrixProduct(n_, n_, n_, D_.data(), F_.data(), WDens);
    }

    //void DensityPurifierBase<gpu_BLAS>::GetEnergyWeightedDensity(Matrix<double>& Fock, Matrix<double>& Dens, Matrix<double>& WDens)
    //{
        //Matrix<double> tmp(Dens.shape());
        //std::shared_ptr<CudaRuntime> cudart = std::dynamic_pointer_cast<CudaRuntime>(blas_rt_);
        //gpuBLAS::MatrixMatrixProduct(*cudart, Fock, Dens, tmp);
        //gpuBLAS::MatrixMatrixProduct(*cudart, X_, X_, Dens, 1.0, 0.0, "N", "T");
        //gpuBLAS::MatrixMatrixProduct(*cudart, Dens, tmp, WDens);
    //}    
} // namespace Purification
