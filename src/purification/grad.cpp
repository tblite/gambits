#include "base.hpp"

namespace Purification
{
    void DensityPurifierBase::GetEnergyWeightedDensity(Matrix<double>& Fock, Matrix<double>& Dens, Matrix<double>& WDens)
    {
        Matrix<double> tmp(Dens.shape());

        cpuBLAS::MatrixMatrixProduct(Fock, Dens, tmp);
        cpuBLAS::MatrixMatrixProduct(X_, X_, Dens, 1.0, 0.0, "N", "T");
        cpuBLAS::MatrixMatrixProduct(Dens, tmp, WDens);
    }   
} // namespace Purification
