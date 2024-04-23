#include "purifier_cpu.hpp"
#include "../tcgmblas_wrap.hpp"

namespace Purification
{
    // this routine just passes back - the trace must have been computed before 
  template<typename T>
  double DensityPurifierCPU<T>::GetTraceP()
  { 

    traceP_=0.0;
    for(size_t i = 0 ; i < n_ ; i++)
        traceP_+=P_(i,i);
    
    return traceP_; 
  }


  // compute trace of density matrix 
  // use GPU kernels to compute trace w/o pulling the entire matrix back to the CPU
  template<typename T>
  double DensityPurifierCPU<T>::ComputeTrace(const Matrix<T>& Matrix) 
  {
    double trace=0.0;
    for(size_t i = 0 ; i < n_ ; i++)
        trace+=Matrix(i,i);
    
    return trace;
  }

  template double DensityPurifierCPU<double>::GetTraceP();
  template double DensityPurifierCPU<float>::GetTraceP();
  template double DensityPurifierCPU<double>::ComputeTrace(const Matrix<double>&);
  template double DensityPurifierCPU<float>::ComputeTrace(const Matrix<float>&);
}