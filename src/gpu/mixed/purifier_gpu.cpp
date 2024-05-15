#include "purifier_gpu.hpp"
#include "linalg.hpp"

namespace Purification
{
    DensityPurifierGPUMixed::DensityPurifierGPUMixed(const size_t ndim, bool trs4)  : 
    DensityPurifierBase{ndim, trs4},
    cudart_{ndim,6}, 
    P_(Shape(ndim, ndim)), P_diag_(ndim),
    P2_(Shape(ndim, ndim)),P2_diag_(ndim)
    {
      timer_ = new GPUTimer();
      timer_->push("Copying");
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
      timer_->pop();
    };

  void DensityPurifierGPUMixed::SetDensity(Matrix<double>& Dens)
  {
    P_diag_ = Dens.get_diagonal();
    P_diag_.copy2device(cudart_);

    for (size_t i = 0 ; i < n_ ; i++)
    {
      for (size_t j = 0 ; j < n_; j++ )
      {
        if (i == j)
        {
          P_(i,j) = 0.0;
        } 
        else
        P_(i,j) = (float)Dens(i,j);
      }
      
    }
    P_.copy2device(cudart_);
  }

  void DensityPurifierGPUMixed::GetDensity(Matrix<double>& Dens)
  {
    P_.copy2host(cudart_);
    P_diag_.copy2host(cudart_);
    
    for (size_t i = 0 ; i < n_ ; i++)
    {
      for (size_t j = 0 ; j < n_; j++ )
      {
        if ( i == j) continue;
        Dens(i,j) = (float)P_(i,j);
      }
    }

    Dens.set_diagonal(P_diag_);

  }


    DensityPurifierGPUMixed::~DensityPurifierGPUMixed() 
    {
      delete timer_;
      delete ctx;
    };

} // namespace Purification
