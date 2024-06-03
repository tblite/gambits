#ifndef GPUSOLVER_H_
#define GPUSOLVER_H_ 
#include <cusolverDn.h>

#include <cstddef>
typedef std::size_t size_t;

namespace gpusolver
{
    class GPUSolver;
    extern "C" GPUSolver* cuSolverSetupDP(const size_t ndim);

    extern "C" GPUSolver* cuSolverSetupSP(const size_t ndim);

    extern "C" void GPUSolverSolveDP(GPUSolver* ptr,
                             double* Fock, 
                             const double* Overlap,
                             double* orbitalEnergies);
    
    extern "C" void GPUSolverSolveSP(GPUSolver* ptr,
                             float* Fock, 
                             const float* Overlap,
                             float* orbitalEnergies);
    
    extern "C" void GPUSolverDelete(GPUSolver* ptr);

} // namespace cusolver
#endif