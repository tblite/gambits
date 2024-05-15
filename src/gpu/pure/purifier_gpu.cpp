#include "purifier_gpu.hpp"
#include "linalg.hpp"

namespace Purification
{
    template<typename T>
    DensityPurifierGPU<T>::DensityPurifierGPU(const size_t ndim, bool trs4)  : 
    DensityPurifierBase{ndim, trs4},
    cudart_{ndim,6}, 
    P_{Shape(ndim, ndim), 0.0}, P2_{Shape(ndim, ndim), 0.0}
    {
      timer_ = new GPUTimer();
      gridSize_ = cudart_.gridSize(ndim, 2);
      P2_.copy2device(cudart_); 
      if (trs4_)
      {
        P3_ = Matrix<T>(Shape(n_, n_), 0.0);
        P3_.copy2device(cudart_);
        P4_ = Matrix<T>(Shape(n_, n_), 0.0);
        P4_.copy2device(cudart_);
      }
    };

  template<>
  void DensityPurifierGPU<float>::SetDensity(Matrix<double>& Dens)
  {

    for (size_t i = 0 ; i < n2_ ; i++)
    {
      P_.data()[i] = (float)Dens.data()[i];
    }
    P_.copy2device(cudart_);
  }

  template<>
  void DensityPurifierGPU<double>::SetDensity(Matrix<double>& Dens)
  {
    P_ = std::move(Dens);
    P_.copy2device(cudart_);
  }

  template<>
  void DensityPurifierGPU<float>::GetDensity(Matrix<double>& Dens)
  {
    P_.copy2host(cudart_);
    for (size_t i = 0 ; i < n2_ ; i++)
    {
      Dens.data()[i] = (double)P_.data()[i];
    }
  }

  template<>
  void DensityPurifierGPU<double>::GetDensity(Matrix<double>& Dens)
  {
    P_.copy2host(cudart_);
    Dens = std::move(P_);
  }

    template<typename T>
    DensityPurifierGPU<T>::~DensityPurifierGPU() 
      {
        
        delete timer_;
        delete ctx;
    };
    template class  DensityPurifierGPU<double>;
    template class  DensityPurifierGPU<float>;
  
} // namespace Purification
