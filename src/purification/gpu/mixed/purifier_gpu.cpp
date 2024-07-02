#include "purifier_gpu.hpp"
#include "linalg.hpp"
#include "../purification_kernels.h"

namespace Purification
{
    DensityPurifierGPUMixed::DensityPurifierGPUMixed(const size_t ndim, int nP)  : 
    DensityPurifierGPUBase{ndim, nP},
    P_(Shape(ndim, ndim)), P_diag_(ndim),
    P2_(Shape(ndim, ndim)),P2_diag_(ndim)
    {
      timer_ = new GPUTimer();
      timer_->push("Copying");
      cudart_.enableAsyncCopy();
      gridSize_ = cudart_.gridSize(ndim, 2);
      P2_.copy2device(cudart_);
      P2_diag_.copy2device(cudart_);
      if (trs4_)
      {
        P3_ = Matrix<float>(Shape(n_, n_), 0.0);
        P3_diag_ = Vector<double>(n_, 0.0);
        P3_.copy2device(cudart_);
        P3_diag_.copy2device(cudart_);
        P4_ = Matrix<float>(Shape(n_, n_), 0.0);
        P4_diag_ = Vector<double>(n_, 0.0);
        P4_.copy2device(cudart_);
        P4_diag_.copy2device(cudart_);
      }

      if(nP == 3)
      {
        P3_ = Matrix<float>(Shape(n_, n_), 0.0);
        P3_diag_ = Vector<double>(n_, 0.0);
        P3_.copy2device(cudart_);
        P3_diag_.copy2device(cudart_);
      }
      timer_->pop();
    };

  void DensityPurifierGPUMixed::SetDensity(Matrix<double>& Dens)
  {
    P_diag_.copy2device(cudart_);
    P_.copy2device(cudart_);
    cudart_.synchronize();
    Purification_kernel::SetMatrixMixed(cudart_, Dens, P_diag_, P_);
  }

  void DensityPurifierGPUMixed::GetDensity(Matrix<double>& Dens)
  {
    Purification_kernel::GetMatrixMixed(cudart_, P_diag_, P_, Dens);
    Dens.copy2host(cudart_);
    cudart_.synchronize();
  }


  DensityPurifierGPUMixed::~DensityPurifierGPUMixed() 
  {

  };

} // namespace Purification
