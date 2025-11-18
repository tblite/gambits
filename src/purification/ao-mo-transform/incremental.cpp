#include "incremental.hpp"

namespace Purification
{
    using namespace cpuBLAS;
    #ifdef _CUDA
    using namespace gpuBLAS;
    template<>
    AOMOTransformerIncremental<gpu_BLAS>::AOMOTransformerIncremental(const int ndim, std::shared_ptr<Run>& blas_rt, std::shared_ptr<Timer>& timer, bool fast, const std::shared_ptr<gpuBLAS::MPRuntime> &mp_rt)
    : AOMOTransformerPure<gpu_BLAS>(ndim, blas_rt,timer),
    mp_rt_(mp_rt)
    {
        tmp_FP32 = Matrix<float>(tmp_.shape(), *blas_rt_); 
        if (blas_rt_->criticalMem())
        {
            F_ini = Matrix<double>(tmp_.shape());
            F_ini_transform = Matrix<double>(tmp_.shape());
            D_ini = Matrix<double>(tmp_.shape());
            D_ini_transform = Matrix<double>(tmp_.shape());
            host_ptr_ = true;
        }
        else
        {
            F_ini = Matrix<double>(tmp_.shape(), *blas_rt_);
            F_ini_transform = Matrix<double>(tmp_.shape(), *blas_rt_);
            D_ini = Matrix<double>(tmp_.shape(), *blas_rt_);
            D_ini_transform = Matrix<double>(tmp_.shape(), *blas_rt_);
        }

    };

    template<>
    AOMOTransformerIncremental<gpu_BLAS>::AOMOTransformerIncremental(const int ndim, std::shared_ptr<Run>& blas_rt, std::shared_ptr<Timer>& timer, bool fast)
    : AOMOTransformerPure<gpu_BLAS>(ndim, blas_rt,timer)
    {
        tmp_FP32 = Matrix<float>(tmp_.shape(), *blas_rt_); 
        if (blas_rt_->criticalMem())
        {
            F_ini = Matrix<double>(tmp_.shape());
            F_ini_transform = Matrix<double>(tmp_.shape());
            D_ini = Matrix<double>(tmp_.shape());
            D_ini_transform = Matrix<double>(tmp_.shape());
            host_ptr_ = true;
        }
        else
        {
            F_ini = Matrix<double>(tmp_.shape(), *blas_rt_);
            F_ini_transform = Matrix<double>(tmp_.shape(), *blas_rt_);
            D_ini = Matrix<double>(tmp_.shape(), *blas_rt_);
            D_ini_transform = Matrix<double>(tmp_.shape(), *blas_rt_);
        }

    };

    template<>
    AOMOTransformerIncremental<gpu_BLAS>::~AOMOTransformerIncremental()
    {
    };


    #endif
    template<>
    AOMOTransformerIncremental<cpu_BLAS>::AOMOTransformerIncremental(const int ndim, std::shared_ptr<Run>& blas_rt, std::shared_ptr<Timer>& timer, bool fast)
    : AOMOTransformerPure<cpu_BLAS>(ndim, blas_rt,timer)
    {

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
    void AOMOTransformerIncremental<cpu_BLAS>::TransformAO2MO(Matrix_<double>& Fock)
    {
        timer_->push("AOMO Transform");
        if (first_iter)
        {   
//            tmp_ = Matrix_<double>(X_.shape());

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
    void AOMOTransformerIncremental<cpu_BLAS>::TransformMO2AO(Matrix_<double>& Dens)
    {
        timer_->push("MOAO Transform");
       if (first_iter)
        {
            //copy into the intial one,
            D_ini = Dens;
        
            MatrixMatrixProduct(*blas_rt_, Dens, X_, tmp_, 1.0, 0.0, "N", "T");
            MatrixMatrixProduct(*blas_rt_, X_, tmp_, Dens, 1.0, 0.0);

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
            MatrixMatrixProduct(*blas_rt_, X_FP32, tmp_FP32, D_FP32, 1.0);

            CopyVectors(D_FP32, Dens);
            AddVectors(1.0, D_ini_transform, Dens); 

        }
        timer_->pop();
    };
    
    #include "incremental-gpu.cpp"

    template class AOMOTransformerIncremental<cpu_BLAS>;
    
} // namespace Purification
