#include "purifier_cpu.hpp"
#include "linalg.hpp"
#include "timer.hpp"

namespace Purification
{
    template<typename T>
    DensityPurifierCPU<T>::DensityPurifierCPU(const size_t ndim, bool trs4)  : 
    DensityPurifierBase{ndim, trs4},
    P_{Shape(ndim, ndim), 0.0}, P2_{Shape(ndim, ndim), 0.0}
    {timer_ = new CPUTimer();};
   
    template<typename T>
    void DensityPurifierCPU<T>::SetDensity(Matrix<double>& Dens)
    {
      P_fp64_ = std::move(Dens);
        
      for (size_t i = 0 ; i < n2_ ; i++)
      {
        P_.data()[i] = (T)P_fp64_.data()[i];
      }
      if (trs4_)
      {
        P3_ = Matrix<T>(Shape(n_, n_), 0.0);
        P4_ = Matrix<T>(Shape(n_, n_), 0.0);
      }
    };

    template<typename T>
    DensityPurifierCPU<T>::~DensityPurifierCPU() 
      {
        for (size_t i = 0 ; i < n2_ ; i++)
        {
          P_fp64_.data()[i] = (double)P_.data()[i];
        }
        delete timer_;
    };


    template class  DensityPurifierCPU<double>;
    template class  DensityPurifierCPU<float>;

} // namespace Purification
