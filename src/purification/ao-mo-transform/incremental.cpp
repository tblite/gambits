#include "incremental.hpp"

namespace Purification
{
    using namespace cpuBLAS;
    #ifdef _CUDA
    using namespace gpuBLAS;
    template<>
    AOMOTransformerIncremental<gpu_BLAS>::AOMOTransformerIncremental(const int ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer)
    : AOMOTransformer(ndim, blas_rt,timer)
    {
        blas_rt_ = std::dynamic_pointer_cast<Run>(blas_rt);
        tmp_ = Matrix<double>(Shape(ndim_, ndim_), *blas_rt_);
        X_ = Matrix<double>(Shape(tmp_.shape()));
        tmp_FP32 = Matrix<float>(tmp_.shape(), *blas_rt_);
        X_FP32 = Matrix<float>(tmp_.shape());
        X_FP32.allocateGPU(*blas_rt_);

        Fock_FP32 = Matrix<float>(tmp_.shape());
        D_FP32 = Matrix<float>(tmp_.shape());

        Fock_FP32.allocateGPU(*blas_rt_);
        D_FP32.allocateGPU(*blas_rt_);
    };

    template<>
    AOMOTransformerIncremental<gpu_BLAS>::~AOMOTransformerIncremental()
    {
        X_FP32.deallocateGPU(*blas_rt_);

        Fock_FP32.deallocateGPU(*blas_rt_);
        D_FP32.deallocateGPU(*blas_rt_);

        X_.deallocateGPU(*blas_rt_);
        tmp_.deallocateGPU(*blas_rt_);
        X_.deallocateGPU(*blas_rt_);
    };

    #endif
    template<>
    AOMOTransformerIncremental<cpu_BLAS>::AOMOTransformerIncremental(const int ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer)
    : AOMOTransformer(ndim, blas_rt,timer)
    {
        blas_rt_ = std::dynamic_pointer_cast<Run>(blas_rt);

    };

    template<>
    AOMOTransformerIncremental<cpu_BLAS>::~AOMOTransformerIncremental()
    {

    };

    template <>
    void AOMOTransformerIncremental<cpu_BLAS>::Reset()
    {
        first_iter = true;
    };

    /// @brief Transform Fock Matrix from AO to MO basis on host
    /// @param F : Fock Matrix object
    template<>
    void AOMOTransformerIncremental<cpu_BLAS>::TransformAO2MO(Matrix<double>& Fock)
    {
        timer_->push("AOMO Transform");
        if (first_iter)
        {   
            tmp_ = Matrix<double>(X_.shape());

            //copy into the intial one,
            F_ini = Fock;
            
            MatrixMatrixProduct(*blas_rt_, Fock, X_, tmp_);
            MatrixMatrixProduct(*blas_rt_, X_, tmp_, Fock, 1.0, 0.0, "T", "N");
            
            
            F_ini_transform = Fock;
            
            tmp_FP32 = Matrix<float>(Fock.shape());
            X_FP32 = Matrix<float>(Fock.shape());
            CopyVectors(*blas_rt_, X_, X_FP32);
            
        }
        else
        {
            Matrix<float> Fock_FP32(Fock.shape());
            // delta F stored in Fock
            AddVectors(-1.0, F_ini, Fock);
            // copy to FP32            
            CopyVectors(Fock, Fock_FP32);

    
            MatrixMatrixProduct(*blas_rt_, Fock_FP32, X_FP32, tmp_FP32);
            MatrixMatrixProduct(*blas_rt_, X_FP32, tmp_FP32, Fock_FP32, 1.0, 0.0, "T", "N");

            CopyVectors(Fock_FP32, Fock);
            AddVectors(1.0, F_ini_transform, Fock); 

        }
        timer_->pop();

    };

    /// @brief Transform Density from MO to AO basis on host
        /// @param Dens : Density Matrix object
    template<>
    void AOMOTransformerIncremental<cpu_BLAS>::TransformMO2AO(Matrix<double>& Dens)
    {
        timer_->push("MOAO Transform");
       if (first_iter)
        {
            //copy into the intial one,
            D_ini = Dens;
        
            MatrixMatrixProduct(*blas_rt_, Dens, X_, tmp_, 1.0, 0.0, "N", "T");
            MatrixMatrixProduct(*blas_rt_, X_, tmp_, Dens, 2.0, 0.0);

            D_ini_transform = Dens;
            first_iter = false;
        }
        else
        {
            Matrix<float> D_FP32(Dens.shape());
            // delta F stored in Fock
            AddVectors(-1.0, D_ini, Dens);
            // copy to FP32
            
            CopyVectors(Dens, D_FP32);
            MatrixMatrixProduct(*blas_rt_, D_FP32, X_FP32, tmp_FP32, 1.0, 0.0, "N", "T");
            MatrixMatrixProduct(*blas_rt_, X_FP32, tmp_FP32, D_FP32, 2.0);

            CopyVectors(D_FP32, Dens);
            AddVectors(1.0, D_ini_transform, Dens); 

        }
        timer_->pop();
    };
    #ifdef _CUDA
        #include "incremental-gpu.cpp"
        template class AOMOTransformerIncremental<gpu_BLAS>;
    #endif
    template class AOMOTransformerIncremental<cpu_BLAS>;
    
} // namespace Purification
