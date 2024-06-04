#include <purification.h>
#include "base.hpp"
#include "cusolver/sygvd.hpp"


namespace gpusolver
{
    GPUSolver* cuSolverSetupSP(const size_t ndim)
    {
        return new cuSolverSYGVD<float>(ndim);
    };

    GPUSolver* cuSolverSetupDP(const size_t ndim)
    {
        return new cuSolverSYGVD<double>(ndim);
    };

    void GPUSolverSolveDP(GPUSolver* ptr, double* Fock, const double* Overlap, double* orbitalEnergies)
    {
        ptr->Solve(Fock,  Overlap, orbitalEnergies);
    };
    
    void GPUSolverSolveSP(GPUSolver* ptr, float* Fock, const float* Overlap, float* orbitalEnergies)
    {
        ptr->Solve(Fock,  Overlap, orbitalEnergies);
    };

    void GPUSolverDelete(GPUSolver* ptr)
    {
        delete ptr;
    };


} // namespace gpusolver
