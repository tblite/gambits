#ifndef GPUSOLVER_BASE_HPP_
#define GPUSOLVER_BASE_HPP_
#include <cstddef>
typedef std::size_t size_t;
#pragma warning(disable:654)
//#include "purification.h"

namespace gpusolver
{   
    class GPUSolver
    {
        protected:
            bool return_coeff_ = true;
        public:

            /// @brief [FP64] Solve the general eigenvalue problem, FC = SCe 
            /// @param Fock Fock Matrix
            /// @param Overlap Overlap Matrix
            /// @param orbitalEnergies orbitale Energies as eigenvalues
            virtual int Solve(double* Fock, const double* Overlap, double* orbitalEnergies) {return -1;};
            /// @brief [FP32] Solve the general eigenvalue problem, FC = SCe
            /// @param Fock Fock Matrix
            /// @param Overlap Overlap Matrix
            /// @param orbitalEnergies orbitale Energies as eigenvalues
            virtual int Solve(float* Fock, const float* Overlap, float* orbitalEnergies) {return -1;};

            virtual void GetDensity(const double* focc, double* Density) {};

            virtual void GetDensity(const float* focc, float* Density) {};

            virtual void GetDensity(const double* coeff, const double* focc, double* Density) {};

            virtual void GetDensity(const float* coeff, const float* focc, float* Density) {};

            bool CoeffOnGPU() {return !return_coeff_;};

            GPUSolver(size_t coeff) {if (coeff == 0) return_coeff_ = false;};
            virtual ~GPUSolver() {};
    };
} // namespace cusolverwrap
#endif