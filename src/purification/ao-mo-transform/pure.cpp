#include "pure.hpp"

namespace Purification
{
    using namespace cpuBLAS;
    #ifdef _CUDA
    using namespace gpuBLAS;
    #endif

    template<>
    AOMOTransformerPure<cpu_BLAS>::AOMOTransformerPure(const int ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer)
    : AOMOTransformer(ndim, blas_rt, timer) 
    {
        blas_rt_ = std::dynamic_pointer_cast<Run>(blas_rt);
        tmp_ = Matrix<double>(Shape(ndim, ndim));
    };

    template<>
    AOMOTransformerPure<gpu_BLAS>::AOMOTransformerPure(const int ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer)
    : AOMOTransformer(ndim, blas_rt, timer)
    {
        blas_rt_ = std::dynamic_pointer_cast<Run>(blas_rt);
        tmp_ = Matrix<double>(Shape(ndim_, ndim_), *blas_rt_);
        X_.allocateGPU(*blas_rt_);
    };

    template<>
    AOMOTransformerPure<cpu_BLAS>::~AOMOTransformerPure()
    {

    };

    template<>
    AOMOTransformerPure<gpu_BLAS>::~AOMOTransformerPure()
    {
        X_.deallocateGPU(*blas_rt_);
    };

    /// @brief Transform Fock Matrix from AO to MO basis on host
    /// @param F : Fock Matrix object
    template<>
    void AOMOTransformerPure<cpu_BLAS>::TransformAO2MO(Matrix<double>& Fock)
    {   
        timer_->push("AOMO Transform");
        if (tmp_.size() == 0) tmp_ = Matrix<double>(X_.shape());
 
        MatrixMatrixProduct(*blas_rt_, Fock, X_, tmp_);
        MatrixMatrixProduct(*blas_rt_, X_, tmp_, Fock, 1.0, 0.0, "T", "N");
        timer_->pop();
    };

    /// @brief Transform Density from MO to AO basis on host
        /// @param Dens : Density Matrix object
    template<>
    void AOMOTransformerPure<cpu_BLAS>::TransformMO2AO(Matrix<double>& Dens)
    {
        timer_->push("MOAO Transform");
        MatrixMatrixProduct(Dens, X_, tmp_, 1.0, 0.0, "N", "T");
        MatrixMatrixProduct(X_, tmp_, Dens, 2.0, 0.0);
        timer_->pop();
    };

    #ifdef _CUDA

    template<>
    void AOMOTransformerPure<gpu_BLAS>::TransformMO2AO(Matrix<double>& Dens)
    {
        timer_->push("MOAO Transform");
        MatrixMatrixProduct(*blas_rt_, Dens, X_, tmp_, 1.0, 0.0, "N", "T");
        MatrixMatrixProduct(*blas_rt_, X_, tmp_, Dens, 2.0, 0.0);
        Dens.copy2host(*blas_rt_);
        blas_rt_->synchronize();
        timer_->pop();
    };

    template<>
    void AOMOTransformerPure<gpu_BLAS>::TransformAO2MO(Matrix<double>& Fock)
    {   
        timer_->push("AOMO Transform");
        //set size of GPU buffer
        if (X_.alloc_on_device()) 
        {
            std::cout << "Update GPU" <<std::endl;
            X_.updateGPUvalues(*blas_rt_);
        }
        
        MatrixMatrixProduct(*blas_rt_, Fock, X_, tmp_);
        MatrixMatrixProduct(*blas_rt_, X_, tmp_, Fock, 1.0, 0.0, "T", "N");
        timer_->pop();
    };

    template class AOMOTransformerPure<gpu_BLAS>;
    #endif
    template class AOMOTransformerPure<cpu_BLAS>;
    
} // namespace Purification
