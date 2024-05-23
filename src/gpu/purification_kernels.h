/* purifier.h */
/* Routines for density matrix purification */
//#include <cuda_runtime.h>
//#include "cublas_v2.h" // tp use explicit cublashandlers


#ifndef PURIFICATION_KERNELS_H_
#define PURIFICATION_KERNELS_H_
#include "../tcgmblas_wrap.hpp"

#define THREADS_PER_BLOCK 512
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
    void UpdateDiagonalMixedGPU(const unsigned long long n,double* d_diag,float *d_matrix,const int gridSize=32);

    /*!
     *
     * \fn void UpdateDiagonalGPU(const unsigned long long n,double* d_matrix,const int gridSize);
     * \brief Extracts the correction to the diagonal from single precision matrix after multiplication
     * \param[in] n - matrix dimension
     * \param[inout] d_matrix    - single precision matrix on device
     * \param[in] gridSize - gridSize for GPU kernel (optional)
     */ 
    void UpdateDiagonalGPU(const unsigned long long n,double* d_matrix,const int gridSize=32);

    /*!
     *
     * \fn void UpdateDiagonalGPU(const unsigned long long n,float *d_matrix,const int gridSize);
     * \brief Corrects the diagonal elements of matrix, such  thaExtracts the correction to the diagonal from single precision matrix after multiplication
     * \param[in] n - matrix dimension
     * \param[inout] d_matrix    - single precision matrix on device
     * \param[in] gridSize - gridSize for GPU kernel (optional)
     */ 
    void UpdateDiagonalGPU(const unsigned long long n,float *d_matrix,const int gridSize=32);

    /*!
     *  void SymmetrizedON2ScalingProductGPU(const unsigned long long n,const double* d_diag1, const float* d_matrix1,
     *                                       const double* d_diag2, const float* d_matrix2, double* d_diag_out, float *d_matrix_out, const int gridSize);
     *  \brief computes B += scale* 0.5*(d*A+A*d), where d is a diagonal matrix and A a non-diagonal matrix
     *  \param[in] n         - matrix dimension
     *  \param[in] d_diag1   - diagonal 1 (double precision) stored as vector on device
     *  \param[in] d_matrix1 - input matrix 1 (float) on device
     *  \param[in] d_diag2   - diagonal 2 (double precision) stored as vector on device
     *  \param[in] d_matrix2 - input matrix 2 (float) on device
     *  \param[out] d_diag_out - output diagonal (double precision) stored as vector on device
     *  \param[out] d_matrix_out - output matrix (float) stored on device 
     * \param[in] gridSize - gridSize for GPU kernel (optional)
     */
    void SymmetrizedON2ScalingProductGPU(const unsigned long long n,const double* d_diag1, const float* d_matrix1,
                                   const double* d_diag2, const float* d_matrix2, double* d_diag_out, float *d_matrix_out, const int gridSize);

    void SetMatrixMixed(CudaRuntime& cudart, Matrix<double>& FP64_matrix, Vector<double>& diag, Matrix<float>& off_diag);

    void GetMatrixMixed(CudaRuntime& cudart, Vector<double>& diag, Matrix<float>& off_diag, Matrix<double>& FP64_matrix);
  
    // cast a SP vector to a DP vector  
    void Fp32toFp64CastGPU(const unsigned long long ndim,const float *MatSP, double *MatDP);
    }
    
}
#endif
