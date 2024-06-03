#include "../../tcgmblas_wrap.hpp"
#include "purifier_gpu.hpp"

namespace Purification
{
    void DensityPurifierGPUMixed::TransformAO2MO(Matrix<double> &Fock)
    {
        timer_->push("Transform Basis");
        if (first_iter)
        {
            //copy into the intial one,
            F_ini = Fock;
            X_.copy2device(cudart_);
            tmp_.copy2device(cudart_);
            Fock.copy2device(cudart_);
            gpuBLAS::MatrixMatrixProduct(cudart_, Fock, X_, tmp_);
            gpuBLAS::MatrixMatrixProduct(cudart_, X_, tmp_, Fock, 1.0, 0.0, "T", "N");
            
            Fock.copy2host(cudart_);
            F_ini_transform = Fock;
            
            tmp_FP32 = Matrix<float>(this->getShape());
            tmp_FP32.copy2device(cudart_);
            X_FP32 = Matrix<float>(this->getShape());
            X_FP32.copy2device(cudart_);
            gpuBLAS::CopyVectors(cudart_, X_, X_FP32);
            
        }
        else
        {
            Matrix<float> Fock_FP32(this->getShape());
            // delta F stored in Fock
            cpuBLAS::AddVectors(-1.0, F_ini, Fock);
            // copy to FP32
            
            cpuBLAS::CopyVectors(Fock, Fock_FP32);

            Fock_FP32.copy2device(cudart_);
            gpuBLAS::MatrixMatrixProduct(cudart_, Fock_FP32, X_FP32, tmp_FP32);
            gpuBLAS::MatrixMatrixProduct(cudart_, X_FP32, tmp_FP32, Fock_FP32, 1.0, 0.0, "T", "N");
            Fock_FP32.copy2host(cudart_);

            cpuBLAS::CopyVectors(Fock_FP32, Fock);
            cpuBLAS::AddVectors(1.0, F_ini_transform, Fock); 

        }
        timer_->pop();
    };

    void DensityPurifierGPUMixed::TransformMO2AO(Matrix<double> &Dens)
    {
        timer_->push("Transform Basis");
        if (first_iter)
        {
            //copy into the intial one,
            D_ini = Dens;
        
            Dens.copy2device(cudart_);
            gpuBLAS::MatrixMatrixProduct(cudart_, Dens, X_, tmp_, 1.0, 0.0, "N", "T");
            gpuBLAS::MatrixMatrixProduct(cudart_, X_, tmp_, Dens, 2.0, 0.0);
            
            Dens.copy2host(cudart_);

            D_ini_transform = Dens;
            first_iter = false;
        }
        else
        {
            Matrix<float> D_FP32(this->getShape());
            // delta F stored in Fock
            cpuBLAS::AddVectors(-1.0, D_ini, Dens);
            // copy to FP32
            
            cpuBLAS::CopyVectors(Dens, D_FP32);

            D_FP32.copy2device(cudart_);
            gpuBLAS::MatrixMatrixProduct(cudart_, D_FP32, X_FP32, tmp_FP32, 1.0, 0.0, "N", "T");
            gpuBLAS::MatrixMatrixProduct(cudart_, X_FP32, tmp_FP32, D_FP32, 2.0);
            D_FP32.copy2host(cudart_);

            cpuBLAS::CopyVectors(D_FP32, Dens);
            cpuBLAS::AddVectors(1.0, D_ini_transform, Dens); 

        }
        timer_->pop();
    };    

} // namespace Purification
