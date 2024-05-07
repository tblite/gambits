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
      timer_ = new CPUTimer();
      gridSize_ = cudart_.gridSize(ndim, 2);
      for (size_t i = 0 ; i < n2_ ; i++)
      {
        P_.data()[i] = (T)P_fp64_.data()[i];
      }
      P_.copy2device(cudart_);
      P2_.copy2device(cudart_); 
      if (trs4_)
      {
        P3_ = Matrix<T>(Shape(n_, n_), 0.0);
        P3_.copy2device(cudart_);
        P4_ = Matrix<T>(Shape(n_, n_), 0.0);
        P4_.copy2device(cudart_);
      }
    };

  template<typename T>
  void DensityPurifierGPU<T>::SetDensity(Matrix<double>& Dens)
  {
    P_fp64_ = std::move(Dens);

    for (size_t i = 0 ; i < n2_ ; i++)
    {
      P_.data()[i] = (T)P_fp64_.data()[i];
    }
    P_.copy2device(cudart_);
  }


    template<typename T>
    DensityPurifierGPU<T>::~DensityPurifierGPU() 
      {
        P_.copy2host(cudart_);
        for (size_t i = 0 ; i < n2_ ; i++)
        {
          P_fp64_.data()[i] = (double)P_.data()[i];
        }
        delete timer_;
    };
    template class  DensityPurifierGPU<double>;
    template class  DensityPurifierGPU<float>;
  
} // namespace Purification
