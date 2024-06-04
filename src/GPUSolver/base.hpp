#ifndef GPUSOLVER_BASE_HPP_
#define GPUSOLVER_BASE_HPP_
//#include "purification.h"

namespace gpusolver
{   
    class GPUSolver
    {
        public:

            /// @brief [FP64] Solve the general eigenvalue problem, FC = SCe 
            /// @param Fock Fock Matrix
            /// @param Overlap Overlap Matrix
            /// @param orbitalEnergies orbitale Energies as eigenvalues
            virtual void Solve(double* Fock, const double* Overlap, double* orbitalEnergies) {};
            /// @brief [FP32] Solve the general eigenvalue problem, FC = SCe
            /// @param Fock Fock Matrix
            /// @param Overlap Overlap Matrix
            /// @param orbitalEnergies orbitale Energies as eigenvalues
            virtual void Solve(float* Fock, const float* Overlap, float* orbitalEnergies) {}; 

            GPUSolver() {};
            virtual ~GPUSolver() {};
    };
} // namespace cusolverwrap
#endif