#include "pure.hpp"

namespace Purification
{
    using namespace cpuBLAS;
    #ifdef _CUDA
    using namespace gpuBLAS;
    #endif

    template<typename blas_impl>
    AOMOTransformerPure<blas_impl>::AOMOTransformerPure(std::shared_ptr<BLASRuntime>& blas_rt)
    : AOMOTransformer(blas_rt)
    {
        blas_rt_ = std::dynamic_pointer_cast<Run>(blas_rt);
    };
    template<typename blas_impl>
    AOMOTransformerPure<blas_impl>::~AOMOTransformerPure()
    {

    };

    /// @brief Transform Fock Matrix from AO to MO basis on host
    /// @param F : Fock Matrix object
    template<typename blas_impl>
    void AOMOTransformerPure<blas_impl>::TransformAO2MO(Matrix<double>& Fock)
    {
        if (tmp_.size() == 0) tmp_ = Matrix<double>(X_.shape());
 
        MatrixMatrixProduct(*blas_rt_, Fock, X_, tmp_);
        MatrixMatrixProduct(*blas_rt_, X_, tmp_, Fock, 1.0, 0.0, "T", "N");

    };

    /// @brief Transform Density from MO to AO basis on host
        /// @param Dens : Density Matrix object
    template<>
    void AOMOTransformerPure<cpu_BLAS>::TransformMO2AO(Matrix<double>& Dens)
    {
        
        MatrixMatrixProduct(Dens, X_, tmp_, 1.0, 0.0, "N", "T");
        MatrixMatrixProduct(X_, tmp_, Dens, 2.0, 0.0);
        
    };

    #ifdef _CUDA

    template<>
    void AOMOTransformerPure<gpu_BLAS>::TransformMO2AO(Matrix<double>& Dens)
    {
        
        MatrixMatrixProduct(Dens, X_, tmp_, 1.0, 0.0, "N", "T");
        MatrixMatrixProduct(X_, tmp_, Dens, 2.0, 0.0);
        
        Dens.copy2host(*blas_rt_);
    };

    template class AOMOTransformerPure<gpu_BLAS>;
    #endif
    template class AOMOTransformerPure<cpu_BLAS>;
    
} // namespace Purification
