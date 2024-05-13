#include "purifier_gpu.hpp"
#include "../tcgmblas_wrap.hpp"

namespace Purification
{
    // this routine just passes back - the trace must have been computed before 
  double DensityPurifierGPUMixed::GetTraceP()
  { 

    traceP_= 0.0;
    traceP_ = gpuBLAS::ComputeTrace(cudart_, P_diag_);
    return traceP_; 
  }


  // compute trace of density matrix 
  // use GPU kernels to compute trace w/o pulling the entire matrix back to the CPU
  double DensityPurifierGPUMixed::ComputeTrace(const Vector<double>& vec) 
  {
    double trace=0.0;
    trace = gpuBLAS::ComputeTrace(cudart_, vec);
    return trace;
  }

}