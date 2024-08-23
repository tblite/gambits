#include "base.hpp"

namespace Purification
{
    
    void DensityPurifierBase::GetEnergyWeightedDensity(Matrix<double>& Fock, Matrix<double>& Dens, Matrix<double>& WDens)
    {
        Matrix<double> tmp(Dens.shape());
        X_ = this->trafo_->GetCoefficients();
        cpuBLAS::MatrixMatrixProduct(Fock, Dens, tmp);
        cpuBLAS::MatrixMatrixProduct(X_, X_, Dens, 1.0, 0.0, "N", "T");
        cpuBLAS::MatrixMatrixProduct(Dens, tmp, WDens);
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
