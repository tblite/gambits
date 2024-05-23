/* purification.cu */
/* Routines for  purification includin  purification including purifier class */

#include <stdio.h>
#include <cstring>
//#include "printmat.h" //DEBUG
#include "purification_kernels.h"

#include <cuda_runtime.h>
#include "cublas_v2.h"
#include "../tcgmblas_wrap.hpp"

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

    __global__ static void SetMixedMatrix(unsigned long long ndim, double* Dens, double* diag, float* off_diag)
    {
      unsigned long long id = blockIdx.y; 
      unsigned long long jd = threadIdx.x+blockIdx.x*blockDim.x;
      if (id < ndim && jd < ndim)
      {
        off_diag[id*ndim+jd] = (float) Dens[id*ndim+jd];
      }

      if (id < ndim)
      {
        diag[id] = Dens[id*ndim+id];
      }

      if (id < ndim)
      {
        off_diag[id*ndim+id] = (float) 0.0;
      }
      __syncthreads();

    }

    __global__ static void GetMixedMatrix(unsigned long long ndim, double* diag, float* off_diag, double* Dens)
    {
      unsigned long long id = blockIdx.y; 
      unsigned long long jd = threadIdx.x+blockIdx.x*blockDim.x;
      if (id < ndim && jd < ndim)
      {
        Dens[id*ndim+jd] = (double) off_diag[id*ndim+jd];
      }

      if (id < ndim)
      {
        Dens[id*ndim+id] = diag[id];
      }
      __syncthreads();
    }

    // computes scale*0.5*(d*A+A*d) 
    __global__ static void SymmetrizedDiagonalMatrixMatrixProductKernel_Mixed(unsigned long long ndim,const double scale,const double* diag,
                                                                              const float* matrixIn,float *matrixOut)
    {
      // unsigned long long id = blockDim.x < ndim ? (blockIdx.x*blockDim.x)%ndim+threadIdx.x : threadIdx.x  ;
      // unsigned long long jd = blockDim.x < ndim ? (blockIdx.x*blockDim.x)/ndim : blockIdx.x ;
      // A.1 B.1 C.1
      // A.2 B.2 C.2
      // A.3 B.3 C.3
      unsigned long long id = blockIdx.y; 
      unsigned long long jd = threadIdx.x+blockIdx.x*blockDim.x;
      // 0.5*(matrix * diag + matrix^T * diag)
      if (id < ndim && jd < ndim)
      {
        matrixOut[id*ndim+jd]+=((float) (0.5*scale*(diag[id]+diag[jd]))*matrixIn[id*ndim+jd]);
      }
    }

    // symmetrize matrix 
    __global__ static void SymmetrizeMatrix(unsigned long long ndim,float *matrix)
    {
      unsigned long long id = blockIdx.y; 
      unsigned long long jd = threadIdx.x+blockIdx.x*blockDim.x;
      // 0.5*(matrix * diag + matrix^T * diag)
      if (id < ndim && jd < ndim)
      {
        matrix[id*ndim+jd]=0.5*(matrix[id*ndim+jd]+matrix[jd*ndim+id]);
      }
    }

    // symmetrize matrix 
    __global__ static void SymmetrizeMatrix(unsigned long long ndim,double *matrix)
    {
      unsigned long long id = blockIdx.y; 
      unsigned long long jd = threadIdx.x+blockIdx.x*blockDim.x;
      // 0.5*(matrix * diag + matrix^T * diag)
      if (id < ndim && jd < ndim)
      {
        matrix[id*ndim+jd]=0.5*(matrix[id*ndim+jd]+matrix[jd*ndim+id]);
      }
    }


    // GPU kernel to bring diagonal elements back into [0,1] range
    __global__ static void ResetDiagonal(double* vecin,const unsigned long long ndim)
    {
      // get the global id and thread id (in vector)
      unsigned long long id = blockIdx.x*blockDim.x+threadIdx.x;
      //Each block gets its own copy in shared memory
      if (id < ndim)
      {
          unsigned long long ii=id*ndim+id;    
          vecin[ii]= (vecin[ii] > 1.0) ? 1.0 : vecin[ii]; 
          vecin[ii]= (vecin[ii] < 0.0) ? 0.0 : vecin[ii];
      }
    }

    // GPU kernel to bring diagonal elements back into [0,1] range
    __global__ static void ResetDiagonal(float* vecin,const unsigned long long ndim)
    {
      // get the global id and thread id (in vector)
      unsigned long long id = blockIdx.x*blockDim.x+threadIdx.x;
      //Each block gets its own copy in shared memory
      if (id < ndim)
      {
          unsigned long long ii=id*ndim+id;    
          vecin[ii]= (vecin[ii] > 1.0f) ? 1.0f : vecin[ii]; 
          vecin[ii]= (vecin[ii] < 0.0f) ? 0.0f : vecin[ii];
      }
    }


    // extract diagonal of matrix on device and zero out afterwards
    __global__ static void ExtractDiagonal(const unsigned long long ndim,double* diag,float* matrix)
    {
      // get the global id and thread id (in vector)
      unsigned long long id = blockIdx.x*blockDim.x+threadIdx.x;
      if (id < ndim)
      {
          diag[id]+=(double) matrix[id*ndim+id]; 
          diag[id]= (diag[id] > 1.0) ? 1.0 : diag[id]; 
          diag[id]= (diag[id] < 0.0) ? 0.0 : diag[id];
          matrix[id*ndim+id]=0.0f;
      }
    }

    // Mixed precision update diagonal case - gets correction from cubically scaling term and also resets diagonal matrix to [0,1] range
    void UpdateDiagonalMixedGPU(const unsigned long long n,double *d_diag,float* d_matrix,const int gridSize)
    {

      // retrieve correction to diagonal from off*off & zero the diagonal of sp matrix
      ExtractDiagonal<<<gridSize,blockSize>>>(n,d_diag,d_matrix); 
    }
    
    // double precision update diagonal - resets diagonal matrix to [0,1] range
    void UpdateDiagonalGPU(const unsigned long long n,double *d_matrix,const int gridSize)
    {

      // retrieve correction to diagonal from off*off & zero the diagonal of sp matrix
      ResetDiagonal<<<gridSize,blockSize>>>(d_matrix,n); 
    }
    // single precision update diagonal - resets diagonal matrix to [0,1] range
    void UpdateDiagonalGPU(const unsigned long long n,float* d_matrix,const int gridSize)
    {

      // retrieve correction to diagonal from off*off & zero the diagonal of sp matrix
      ResetDiagonal<<<gridSize,blockSize>>>(d_matrix,n);
    }

    void GetMatrixMixed(CudaRuntime& cudart, Vector<double>& diag, Matrix<float>& off_diag, Matrix<double>& FP64_matrix)
    {
      dim3 nThreadsPerBlock(cudart.blockSize(),1);
      dim3 nBlocksPerGrid(cudart.gridSize(diag.size(), 1),diag.size());
      GetMixedMatrix<<<nBlocksPerGrid,nThreadsPerBlock>>>(diag.size(), diag.gpu_data(), off_diag.gpu_data(), FP64_matrix.gpu_data());
      cudaError_t istat = cudaGetLastError();
      get_cuda_error(istat);
    }

    void SetMatrixMixed(CudaRuntime& cudart, Matrix<double>& FP64_matrix, Vector<double>& diag, Matrix<float>& off_diag)
    {
      dim3 nThreadsPerBlock(cudart.blockSize(),1);
      dim3 nBlocksPerGrid(cudart.gridSize(diag.size(), 1),diag.size());
      SetMixedMatrix<<<nBlocksPerGrid,nThreadsPerBlock>>>(diag.size(), FP64_matrix.gpu_data(), diag.gpu_data(), off_diag.gpu_data());
      cudaError_t istat = cudaGetLastError();
      get_cuda_error(istat);
    }


    // computes 0.25(D1*D2 + D1^T*D2 + D1*D2^T + D1^T*D2^T) \approx d1*d2+ 0.5*(d1*A2+A2*d1) + 0.5*(d2*A1+A1*d2) 
    // symmetrization enforces symmetric matrices as output 
    // miniscules denote diagonal matrices, A's full matrix without diagonal
    void SymmetrizedON2ScalingProductGPU(const unsigned long long n,const double* d_diag1, const float* d_matrix1,
                               const double* d_diag2, const float* d_matrix2, double* d_diag_out, float *d_matrix_out, const int gridSize)
    {
      
      // diagonal * diagonal 
      //ElementWiseProduct<<<gridSize,blockSize>>>(n,d_diag1,d_diag2,d_diag_out);

      dim3 nThreadsPerBlock(blockSize,1);
      dim3 nBlocksPerGrid(ceil((double)(n)/double(blockSize)),n);
      // diagonal * offdiagonal 
      if(d_diag1 == d_diag2 && d_matrix1 == d_matrix2) 
      {
        double two=2.0;
        SymmetrizedDiagonalMatrixMatrixProductKernel_Mixed<<<nBlocksPerGrid,nThreadsPerBlock>>>(n,two,d_diag1,d_matrix1,d_matrix_out);
      } else {
        double one=1.0;
        SymmetrizedDiagonalMatrixMatrixProductKernel_Mixed<<<nBlocksPerGrid,nThreadsPerBlock>>>(n,one,d_diag1,d_matrix2,d_matrix_out);       
        SymmetrizedDiagonalMatrixMatrixProductKernel_Mixed<<<nBlocksPerGrid,nThreadsPerBlock>>>(n,one,d_diag2,d_matrix1,d_matrix_out); 
      }
      SymmetrizeMatrix<<<nBlocksPerGrid,nThreadsPerBlock>>>(n,d_matrix_out);

    }


  } // namespace Purification_kernel
} // namespace Purification
