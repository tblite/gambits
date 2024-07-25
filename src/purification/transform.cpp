#include "tcgmblas_wrap.hpp"
#include "base.hpp"

namespace Purification
{   
    /// @brief Transform Fock Matrix from AO to MO basis on host
    /// @param F : Fock Matrix object
    void DensityPurifierBase::TransformAO2MO(Matrix<double>& Fock)
    {
        timer_->push("Transform Basis");
        Matrix<double> tmp(this->getShape(), 0.0);
 
        cpuBLAS::MatrixMatrixProduct(Fock, X_, tmp);
        cpuBLAS::MatrixMatrixProduct(X_, tmp, Fock, 1.0, 0.0, "T", "N");
        
        timer_->pop();
    };

    /// @brief Transform Density from MO to AO basis on host
        /// @param Dens : Density Matrix object
    void DensityPurifierBase::TransformMO2AO(Matrix<double>& Dens)
    {
        timer_->push("Transform Basis");
        Matrix<double> tmp(this->getShape());
        
        cpuBLAS::MatrixMatrixProduct(Dens, X_, tmp, 1.0, 0.0, "N", "T");
        cpuBLAS::MatrixMatrixProduct(X_, tmp, Dens, 2.0, 0.0);
        timer_->pop();
    };

} // namespace Purification
