#include "../tcgmblas_wrap.hpp"
#include "base.hpp"

namespace Purification
{
    void DensityPurifierGPUBase::TransformAO2MO(Matrix<double>& Fock)
    {
       
        if (n_ < (size_t)1500)
        {
            timer_->push("Transform Basis AO2MO CPU");
            cpuBLAS::MatrixMatrixProduct(Fock, X_, tmp_);
            cpuBLAS::MatrixMatrixProduct(X_, tmp_, Fock, 1.0, 0.0, "T", "N");
            timer_->pop();
        }
        else
        {
            timer_->push("Copying");
            X_.copy2device(cudart_);
            tmp_.copy2device(cudart_);
            Fock.copy2device(cudart_);
            timer_->pop();
            timer_->push("Transform Basis AO2MO");
            gpuBLAS::MatrixMatrixProduct(cudart_, Fock, X_, tmp_);
            gpuBLAS::MatrixMatrixProduct(cudart_, X_, tmp_, Fock, 1.0, 0.0, "T", "N");

            timer_->pop(); 
        }
        
    };

    void DensityPurifierGPUBase::TransformMO2AO(Matrix<double>& Dens)
    {
        timer_->push("Transform Basis MO2AO");
        if (n_ < 1500)
        {
            Dens.copy2host(cudart_);
            cpuBLAS::MatrixMatrixProduct(Dens, X_, tmp_, 1.0, 0.0, "N", "T");
            cpuBLAS::MatrixMatrixProduct(X_, tmp_, Dens, 2.0, 0.0);
        }
        else
        {
            gpuBLAS::MatrixMatrixProduct(cudart_, Dens, X_, tmp_, 1.0, 0.0, "N", "T");
            gpuBLAS::MatrixMatrixProduct(cudart_, X_, tmp_, Dens, 2.0, 0.0);
    
            Dens.copy2host(cudart_);
        }
        
        timer_->pop();
    };
} // namespace Purification
