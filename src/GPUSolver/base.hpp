#pragma once
#include "tcgmblas_wrap.hpp"

namespace gpusolver
{
    class GPUSolver
    {
        public:

            /// @brief [FP64] Solve the general eigenvalue problem, FC = SCe 
            /// @param Fock Fock Matrix
            /// @param Overlap Overlap Matrix
            /// @param orbitalEnergies orbitale Energies as eigenvalues
            virtual void Solve(double* Fock, const double* Overlap, double* orbitalEnergies) = 0;
            /// @brief [FP32] Solve the general eigenvalue problem, FC = SCe
            /// @param Fock Fock Matrix
            /// @param Overlap Overlap Matrix
            /// @param orbitalEnergies orbitale Energies as eigenvalues
            virtual void Solve(float* Fock, const float* Overlap, float* orbitalEnergies) = 0; 

            GPUSolver() {};
            ~GPUSolver() {};
    }
} // namespace cusolverwrap