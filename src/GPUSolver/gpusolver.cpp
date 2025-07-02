#ifdef _CUDA
#include "gpusolver.h"
#include "base.hpp"
#include "cusolver/sygvd.hpp"


namespace gpusolver
{
    GPUSolver* cuSolverSetupSP(const size_t ndim, size_t coeff)
    {
        return new cuSolverSYGVD<float>(ndim, coeff);
    };

    GPUSolver* cuSolverSetupDP(const size_t ndim, size_t coeff)
    {
        return new cuSolverSYGVD<double>(ndim, coeff);
    };

    void GPUSolverSolveDP(GPUSolver* ptr, double* Fock, const double* Overlap, double* orbitalEnergies, int info)
    {
        info = ptr->Solve(Fock,  Overlap, orbitalEnergies);
    };
    
    void GPUSolverSolveSP(GPUSolver* ptr, float* Fock, const float* Overlap, float* orbitalEnergies, int info)
    {
        info = ptr->Solve(Fock,  Overlap, orbitalEnergies);
    };

    void GPUSolverGetDensityDP(GPUSolver* ptr, const double* coeff, const double* focc, double* Density)
    {
        if (ptr->CoeffOnGPU())
        {
            ptr->GetDensity(focc, Density);
        }
        else
        {
            ptr->GetDensity(coeff, focc, Density);
        }
    };

    void GPUSolverGetDensitySP(GPUSolver* ptr, const float* coeff, const float* focc, float* Density)
    {
        if (ptr->CoeffOnGPU())
        {
            ptr->GetDensity(focc, Density);
        }
        else
        {
            ptr->GetDensity(coeff, focc, Density);
        }
    }; 


    void GPUSolverDelete(GPUSolver* ptr)
    {
        delete ptr;
    };


} // namespace gpusolver

#endif // _CUDA