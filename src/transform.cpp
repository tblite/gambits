#include "tcgmblas_wrap.hpp"
#include "base.hpp"

namespace Purification
{
    void DensityPurifierBase::TransformAO2MO(const Matrix<double>& Fock)
    {
        timer_->push("Transform Basis");
        Matrix<double> tmp(this->getShape());
        
        cpuBLAS::SymMatrixMatrixProduct(Fock, X_, tmp);
        cpuBLAS::SymMatrixMatrixProduct(X_, tmp, Fock);
        timer_->pop();
    };
} // namespace Purification
