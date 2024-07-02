#ifndef GPUSOLVER_H_
#define GPUSOLVER_H_ 

#include <cstddef>
typedef std::size_t size_t;

#define RETURN_COEFF_FALSE 0
#define RETUNR_COEFF_TRUE 1

namespace gpusolver
{
    class GPUSolver;

    extern "C" GPUSolver* cuSolverSetupDP(const size_t ndim, size_t coeff=RETUNR_COEFF_TRUE);

    extern "C" GPUSolver* cuSolverSetupSP(const size_t ndim, size_t coeff=RETUNR_COEFF_TRUE);

    extern "C" void GPUSolverSolveDP(GPUSolver* ptr,
                             double* Fock, 
                             const double* Overlap,
                             double* orbitalEnergies,
                             int info);
    
    extern "C" void GPUSolverSolveSP(GPUSolver* ptr,
                             float* Fock, 
                             const float* Overlap,
                             float* orbitalEnergies,
                             int info);

    extern "C" void GPUSolverGetDensityDP(GPUSolver* ptr,
                                          const double* coeff, 
                                          const double* focc, 
                                          double* Density);

    extern "C" void GPUSolverGetDensitySP(GPUSolver* ptr,
                                          const float* coeff, 
                                          const float* focc, 
                                          float* Density);                                      
    
    extern "C" void GPUSolverDelete(GPUSolver* ptr);

} // namespace gpusolver
#endif