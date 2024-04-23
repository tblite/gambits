#include "purifier_gpu.hpp"
#include "../tcgmblas_wrap.hpp"

namespace Purification
{
    // this routine just passes back - the trace must have been computed before 
  template<typename T>
  double DensityPurifierGPU<T>::GetTraceP()
  { 

    traceP_=0.0;
    traceP_= gpuBLAS::ComputeTrace(cudart_, P_fp64_);
    return traceP_; 
  }


  // compute trace of density matrix 
  // use GPU kernels to compute trace w/o pulling the entire matrix back to the CPU
  template<typename T>
  double DensityPurifierGPU<T>::ComputeTrace(const Matrix<T>& Matrix) 
  {
    double trace=0.0;
    trace = gpuBLAS::ComputeTrace(cudart_, Matrix);
    return trace;
  }

  template double DensityPurifierGPU<double>::GetTraceP();
  template double DensityPurifierGPU<float>::GetTraceP();
  template double DensityPurifierGPU<double>::ComputeTrace(const Matrix<double>&);
  template double DensityPurifierGPU<float>::ComputeTrace(const Matrix<float>&);
}