#include "purifier_class.hpp"
#include "tcgmblas_wrap.hpp"

namespace Purification
{
    // this routine just passes back - the trace must have been computed before 
  double DensityPurifier::GetTraceP()
  {
    traceP_=0.0;
    if(dogpu_==PURIFICATION_RUN_CPU)
    {
      if(precision_==PURIFICATION_PRECISION_FP64 || precision_==PURIFICATION_PRECISION_APPROX_FP64_ON2) traceP_=ComputeTrace(P_fp64_);
      if(precision_==PURIFICATION_PRECISION_FP32) traceP_=ComputeTrace(P_fp32_);
      if(precision_==PURIFICATION_PRECISION_MIXED) traceP_=ComputeTrace(Pdiag_fp64_);
    } else if(dogpu_==PURIFICATION_RUN_GPU)
    {
      if(precision_==PURIFICATION_PRECISION_FP64) traceP_= gpuBLAS::ComputeTrace(cudart_, P_fp64_);
      if(precision_==PURIFICATION_PRECISION_FP32) traceP_= gpuBLAS::ComputeTrace(cudart_, P_fp32_);
      if(precision_==PURIFICATION_PRECISION_MIXED) traceP_= gpuBLAS::ComputeTrace(cudart_, Pdiag_fp64_);
    }
    return traceP_; 
  }


  // compute trace of density matrix 
  // use GPU kernels to compute trace w/o pulling the entire matrix back to the CPU
  double DensityPurifier::ComputeTrace(const Matrix<double>& Matrix) 
  {
    double trace=0.0;
    if(dogpu_==PURIFICATION_RUN_CPU)
    {
    for(size_t i = 0 ; i < n_ ; i++)
        trace+=Matrix(i,i);
    }
    else 
    {
      trace = gpuBLAS::ComputeTrace(cudart_, Matrix);
    }
    return trace;
  }

  double DensityPurifier::ComputeTrace(const Matrix<float>& Matrix) 
  {
    double trace=0.0;
    if(dogpu_==PURIFICATION_RUN_CPU)
    {
    for(size_t i = 0; i < n_ ; i++)
        trace+=(double)Matrix(i,i);
    }
    else
    {
      trace = gpuBLAS::ComputeTrace(cudart_, Matrix);
    }
    return trace;
  }

  double DensityPurifier::ComputeTrace(const Vector<double>& diag) 
  { 
    if(dogpu_==PURIFICATION_RUN_CPU)
    {
      return diag.sum();
    }
    else
    {
      return gpuBLAS::ComputeTrace(cudart_, diag);
    }
  }
}