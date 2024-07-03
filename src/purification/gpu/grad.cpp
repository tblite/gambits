#include "base.hpp"

namespace Purification
{
    void DensityPurifierGPUBase::GetEnergyWeightedDensity(Matrix<double>& Fock, Matrix<double>& Dens, Matrix<double>& WDens)
    {
        Matrix<double> tmp(Dens.shape());
        
        gpuBLAS::MatrixMatrixProduct(cudart_, Fock, Dens, tmp);
        gpuBLAS::MatrixMatrixProduct(cudart_, X_, X_, Dens, 1.0, 0.0, "N", "T");
        gpuBLAS::MatrixMatrixProduct(cudart_, Dens, tmp, WDens);
        WDens.copy2host(cudart_);
        cudart_.synchronize();
    }   
} // namespace Purification
