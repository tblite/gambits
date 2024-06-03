#include "purifier_gpu.hpp"
#include "linalg.hpp"

namespace Purification
{
    template<typename T>
    DensityPurifierGPU<T>::DensityPurifierGPU(const size_t ndim, int nP)  : 
    DensityPurifierGPUBase{ndim, nP},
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
      if (nP == 3)
      {
        P3_ = Matrix<T>(Shape(n_, n_), 0.0);
        P3_.copy2device(cudart_);
      }
    };


  template<typename T>
  void DensityPurifierGPU<T>::SetDensity(Matrix<double>& Dens)
  {
    gpuBLAS::CopyVectors(cudart_, Dens, P_);
  }

  template<typename T>
  void DensityPurifierGPU<T>::GetDensity(Matrix<double>& Dens)
  {
    gpuBLAS::CopyVectors(cudart_, P_, Dens);
    Dens.copy2host(cudart_);
  }

    template<typename T>
    DensityPurifierGPU<T>::~DensityPurifierGPU() 
      {
        
    };
    template class  DensityPurifierGPU<double>;
    template class  DensityPurifierGPU<float>;
    template void DensityPurifierGPU<float>::SetDensity(Matrix<double>& Dens);
    template void DensityPurifierGPU<double>::SetDensity(Matrix<double>& Dens);
    template void DensityPurifierGPU<float>::GetDensity(Matrix<double>& Dens);
    template void DensityPurifierGPU<double>::GetDensity(Matrix<double>& Dens);
  
} // namespace Purification
