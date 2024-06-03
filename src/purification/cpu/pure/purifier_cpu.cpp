#include "purifier_cpu.hpp"
#include "linalg.hpp"
#include "timer.hpp"
#include "../../tcgmblas_wrap.hpp"

namespace Purification
{
  template <typename T>
  DensityPurifierCPU<T>::DensityPurifierCPU(const size_t ndim, int nP) : DensityPurifierBase{ndim, nP},
                                                                         P_{Shape(ndim, ndim), 0.0}, P2_{Shape(ndim, ndim), 0.0}
  {
    timer_ = new CPUTimer();
    if (trs4_)
    {
      P3_ = Matrix<T>(Shape(n_, n_), 0.0);
      P4_ = Matrix<T>(Shape(n_, n_), 0.0);
    }
    if (nP == 3)
    {
      P3_ = Matrix<T>(Shape(n_, n_), 0.0);
    }
  };

  template <>
  void DensityPurifierCPU<float>::SetDensity(Matrix<double> &Dens)
  {

    for (size_t i = 0; i < n2_; i++)
    {
      P_.data()[i] = (float)Dens.data()[i];
    }
  };

  template <>
  void DensityPurifierCPU<double>::SetDensity(Matrix<double> &Dens)
  {

    P_ = std::move(Dens);
  };

  template <>
  void DensityPurifierCPU<float>::GetDensity(Matrix<double> &Dens)
  {
    for (size_t i = 0; i < n2_; i++)
    {
      Dens.data()[i] = (double)P_.data()[i];
    }
  }

  template <>
  void DensityPurifierCPU<double>::GetDensity(Matrix<double> &Dens)
  {
    Dens = std::move(P_);
  }

  template <typename T>
  DensityPurifierCPU<T>::~DensityPurifierCPU()
  {
    delete timer_;
    delete ctx;
  };

  template class DensityPurifierCPU<double>;
  template class DensityPurifierCPU<float>;

} // namespace Purification
