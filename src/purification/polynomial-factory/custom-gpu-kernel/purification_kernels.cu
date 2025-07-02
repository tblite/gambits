#ifdef _CUDA
/* purification.cu */
/* Routines for  purification includin  purification including purifier class */
#pragma warning(disable:2282)
// #include "printmat.h" //DEBUG
#include "purification_kernels.h"

namespace Purification
{
    namespace Purification_kernel
    {

        // get block/grid dimensions (for GPU kernels)
        // Number of threads in each thread block
        int blockSize = THREADS_PER_BLOCK;

        /*
        // cast vector from single to double precision
        __global__  static  void CastMatrixSPToDP(const unsigned long long ntot, const float *MatIn, double *MatOut)
        {
          unsigned long long id = blockIdx.x*blockDim.x+threadIdx.x;
          if(id < ntot) MatOut[id]=(double) MatIn[id]; //fast_float2double(MatIn[id]);
          __syncthreads();
        }
        */

        __global__ static void SetMixedMatrix(unsigned long long ndim, double *Dens, double *diag, float *off_diag)
        {
            unsigned long long id = blockIdx.y;
            unsigned long long jd = threadIdx.x + blockIdx.x * blockDim.x;
            if (id < ndim && jd < ndim)
            {
                off_diag[id * ndim + jd] = (float)Dens[id * ndim + jd];
            }

            if (id < ndim)
            {
                diag[id] = Dens[id * ndim + id];
            }

            if (id < ndim)
            {
                off_diag[id * ndim + id] = (float)0.0;
            }
            __syncthreads();
        }

        __global__ static void GetMixedMatrix(unsigned long long ndim, double *diag, float *off_diag, double *Dens)
        {
            unsigned long long id = blockIdx.y;
            unsigned long long jd = threadIdx.x + blockIdx.x * blockDim.x;
            if (id < ndim && jd < ndim)
            {
                Dens[id * ndim + jd] = (double)off_diag[id * ndim + jd];
            }

            if (id < ndim)
            {
                Dens[id * ndim + id] = diag[id];
            }
            __syncthreads();
        }

        // GPU kernel to bring diagonal elements back into [0,1] range
        __global__ static void ResetDiagonal(double *vecin, const unsigned long long ndim)
        {
            // get the global id and thread id (in vector)
            unsigned long long id = blockIdx.x * blockDim.x + threadIdx.x;
            // Each block gets its own copy in shared memory
            if (id < ndim)
            {
                unsigned long long ii = id * ndim + id;
                vecin[ii] = (vecin[ii] > 1.0) ? 1.0 : vecin[ii];
                vecin[ii] = (vecin[ii] < 0.0) ? 0.0 : vecin[ii];
            }
        }

        // GPU kernel to bring diagonal elements back into [0,1] range
        __global__ static void ResetDiagonal(float *vecin, const unsigned long long ndim)
        {
            // get the global id and thread id (in vector)
            unsigned long long id = blockIdx.x * blockDim.x + threadIdx.x;
            // Each block gets its own copy in shared memory
            if (id < ndim)
            {
                unsigned long long ii = id * ndim + id;
                vecin[ii] = (vecin[ii] > 1.0f) ? 1.0f : vecin[ii];
                vecin[ii] = (vecin[ii] < 0.0f) ? 0.0f : vecin[ii];
            }
        }

        // extract diagonal of matrix on device and zero out afterwards
        __global__ static void ExtractDiagonal(const unsigned long long ndim, double *diag, float *matrix)
        {
            // get the global id and thread id (in vector)
            unsigned long long id = blockIdx.x * blockDim.x + threadIdx.x;
            if (id < ndim)
            {
                diag[id] += (double)matrix[id * ndim + id];
                diag[id] = (diag[id] > 1.0) ? 1.0 : diag[id];
                diag[id] = (diag[id] < 0.0) ? 0.0 : diag[id];
                matrix[id * ndim + id] = 0.0f;
            }
        }

        // extract diagonal of matrix on device and zero out afterwards
        __global__ static void ShiftDiagTerm(const unsigned long long ndim, double shift, double *matrix)
        {
            // get the global id and thread id (in vector)
            unsigned long long id = blockIdx.x * blockDim.x + threadIdx.x;
            if (id < ndim)
            {
                matrix[id * ndim + id] += shift;
            }
        }

        /// @brief Reset diagonal vs. off diagonal seperation [Mixed precision case]
        /// @param n dimension of diagonal
        /// @param d_diag diagonal device pointer
        /// @param d_matrix off-diagonal device pointer
        /// @param gridSize gridSIze to be used in Kernel call
        void UpdateDiagonalMixedGPU(const CudaRuntime& cudart, const unsigned long long n, double *d_diag, float *d_matrix)
        {
            dim3 nThreadsPerBlock(cudart.blockSize(), 1);
            dim3 nBlocksPerGrid(cudart.gridSize(n, 1), 1);
            // retrieve correction to diagonal from off*off & zero the diagonal of sp matrix
            ExtractDiagonal<<<nBlocksPerGrid, nThreadsPerBlock, 0, cudart.getStream()>>>(n, d_diag, d_matrix);
        }

        /// @brief Reset diagonal of FP64 Matrix in range [0,1]
        /// @param n dimension of diagonal
        /// @param d_matrix Matrix device pointer
        /// @param gridSize gridsize fo rkernel call
        void UpdateDiagonalGPU(const CudaRuntime& cudart, const unsigned long long n, double *d_matrix)
        {
            dim3 nThreadsPerBlock(cudart.blockSize(), 1);
            dim3 nBlocksPerGrid(cudart.gridSize(n, 1), 1);
            // retrieve correction to diagonal from off*off & zero the diagonal of sp matrix
            ResetDiagonal<<<nBlocksPerGrid, nThreadsPerBlock, 0, cudart.getStream()>>>(d_matrix, n);
        }

        /// @brief Reset diagonal of FP32 Matrix in range [0,1]
        /// @param n dimension of diagonal
        /// @param d_matrix Matrix device pointer
        /// @param gridSize gridsize fo rkernel call
        void UpdateDiagonalGPU(const CudaRuntime& cudart, const unsigned long long n, float *d_matrix)
        {
            dim3 nThreadsPerBlock(cudart.blockSize(), 1);
            dim3 nBlocksPerGrid(cudart.gridSize(n, 1), 1);
            // retrieve correction to diagonal from off*off & zero the diagonal of sp matrix
            ResetDiagonal<<<nBlocksPerGrid, nThreadsPerBlock, 0, cudart.getStream()>>>(d_matrix, n);
        }
        
        /// @brief Build FP64 Matrix from FP32 off-digonal Matrix and FP64 diagonal vector
        /// @param cudart CUDA runtime
        /// @param diag diagonal values in FP64
        /// @param off_diag off-diagonal matrix in FP32, Trace = 0
        /// @param FP64_matrix FP64 output Matrix
        void GetMatrixMixed(CudaRuntime &cudart, gpu::Vector_<double> &diag, gpu::Matrix_<float> &off_diag, gpu::Matrix_<double> &FP64_matrix)
        {
            dim3 nThreadsPerBlock(cudart.blockSize(), 1);
            dim3 nBlocksPerGrid(cudart.gridSize(diag.size(), 1), diag.size());
            GetMixedMatrix<<<nBlocksPerGrid, nThreadsPerBlock, 0, cudart.getStream()>>>(diag.size(), diag.gpu_data(), off_diag.gpu_data(), FP64_matrix.gpu_data());
            cudaError_t istat = cudaGetLastError();
            get_cuda_error(istat);
        }

        /// @brief Seperate FP64 matrix into FP32 off-digonal Matrix and FP64 diagonal vector
        /// @param cudart CUDA runtime
        /// @param FP64_matrix Input FP64 Matrix
        /// @param diag FP64 vector holding diagonal values
        /// @param off_diag FP32 off-diagonal matrix
        void SetMatrixMixed(CudaRuntime &cudart, gpu::Matrix_<double> &FP64_matrix, gpu::Vector_<double> &diag, gpu::Matrix_<float> &off_diag)
        {
            dim3 nThreadsPerBlock(cudart.blockSize(), 1);
            dim3 nBlocksPerGrid(cudart.gridSize(diag.size(), 1), diag.size());
            SetMixedMatrix<<<nBlocksPerGrid, nThreadsPerBlock, 0, cudart.getStream()>>>(diag.size(), FP64_matrix.gpu_data(), diag.gpu_data(), off_diag.gpu_data());
            cudaError_t istat = cudaGetLastError();
            get_cuda_error(istat);
        }

        void ShiftDiagTerm(const CudaRuntime& cudart, const double shift, gpu::Matrix_<double>& mat)
        {
            dim3 nThreadsPerBlock(cudart.blockSize(), 1);
            size_t nBlocksPerGrid = cudart.gridSize(mat.shape().first, 1);
            ShiftDiagTerm<<<nBlocksPerGrid, nThreadsPerBlock, 0, cudart.getStream()>>>(mat.shape().first, shift, mat.gpu_data());
            cudaError_t istat = cudaGetLastError();
            get_cuda_error(istat);
        }

        // computes 0.25(D1*D2 + D1^T*D2 + D1*D2^T + D1^T*D2^T) \approx d1*d2+ 0.5*(d1*A2+A2*d1) + 0.5*(d2*A1+A1*d2)
        // symmetrization enforces symmetric matrices as output
        // miniscules denote diagonal matrices, A's full matrix without diagonal
        
    } // namespace Purification_kernel
} // namespace Purification
#endif // _CUDA