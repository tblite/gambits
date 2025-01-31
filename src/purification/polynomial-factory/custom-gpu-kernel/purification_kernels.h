/* purifier.h */
/* Routines for density matrix purification */
// #include <cuda_runtime.h>
// #include "cublas_v2.h" // tp use explicit cublashandlers

#ifndef PURIFICATION_KERNELS_H_
#define PURIFICATION_KERNELS_H_
#pragma warning(disable : 2282)
#pragma warning(disable : 815)
#pragma warning(disable : 858)
#include "../../lahva_wrap.hpp"

// #define THREADS_PER_BLOCK 512
namespace Purification
{
    namespace Purification_kernel
    {

        /*!
         *
         * \fn void UpdateDiagonalMixedGPU(const unsigned long long n,double* d_diag,float *d_matrix,const int gridSize);
         * \brief Extracts the correction to the diagonal from single precision matrix after multiplication
         * \param[in] n - matrix dimension
         * \param[inout] d_diag      - vector for diagonals (fp64) on device
         * \param[inout] d_matrix    - single precision matrix on device
         * \param[in] gridSize - gridSize for GPU kernel (optional)
         */
        void UpdateDiagonalMixedGPU(const CudaRuntime &cudart, const unsigned long long n, double *d_diag, float *d_matrix);

        /*!
         *
         * \fn void UpdateDiagonalGPU(const unsigned long long n,double* d_matrix,const int gridSize);
         * \brief Extracts the correction to the diagonal from single precision matrix after multiplication
         * \param[in] n - matrix dimension
         * \param[inout] d_matrix    - single precision matrix on device
         * \param[in] gridSize - gridSize for GPU kernel (optional)
         */
        void UpdateDiagonalGPU(const CudaRuntime &cudart, const unsigned long long n, double *d_matrix);

        /*!
         *
         * \fn void UpdateDiagonalGPU(const unsigned long long n,float *d_matrix,const int gridSize);
         * \brief Corrects the diagonal elements of matrix, such  thaExtracts the correction to the diagonal from single precision matrix after multiplication
         * \param[in] n - matrix dimension
         * \param[inout] d_matrix    - single precision matrix on device
         * \param[in] gridSize - gridSize for GPU kernel (optional)
         */
        void UpdateDiagonalGPU(const CudaRuntime &cudart, const unsigned long long n, float *d_matrix);

        void SetMatrixMixed(CudaRuntime &cudart, gpu::Matrix_<double> &FP64_matrix, gpu::Vector_<double> &diag, gpu::Matrix_<float> &off_diag);

        void GetMatrixMixed(CudaRuntime &cudart, gpu::Vector_<double> &diag, gpu::Matrix_<float> &off_diag, gpu::Matrix_<double> &FP64_matrix);

        // cast a SP vector to a DP vector
        void Fp32toFp64CastGPU(const unsigned long long ndim, const float *MatSP, double *MatDP);

        void ShiftDiagTerm(const CudaRuntime &cudart, const double shift, gpu::Matrix_<double> &mat);
    }

}
#endif
