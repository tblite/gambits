#ifndef GPUSOLVER_SYGVD_HPP_
#define GPUSOLVER_SYGVD_HPP_
#include "../base.hpp"
#include "tcgmblas_wrap.hpp"
namespace gpusolver
{   
    template<typename T>
    class cuSolverSYGVD : public GPUSolver
    {
        private:
            
            //Runtimes
            CudaRuntime cudart_;
            cuSolverRuntime cusolvRT_;
            
            //what type of eigenvalue problem do we solve
            cusolverEigType_t itype_ = CUSOLVER_EIG_TYPE_1;     // A*x = (lambda)*B*x
            cusolverEigMode_t jobz_ = CUSOLVER_EIG_MODE_VECTOR; // compute eigenvalues and eigenvectors.
            cublasFillMode_t uplo_ = CUBLAS_FILL_MODE_LOWER;
            
            int lwork_;
            Vector<T> work_;
            Vector<int> info_ = Vector<int>(1, 0);
            const int ndim_;
            //Save Fock Matrix afterwards, coefficients
            Matrix<T> Fock_;
            Matrix<T> Overlap_;
            Matrix<T> oen_;
            Matrix<T> scratch_;
            Matrix<T> Dens_;
            Vector<T> focc_;

            void prep_(T* Fock, T* Overlap, T* OEnergies);
            void solve_(T* Fock, T* Overlap, T* OEnergies);

            GPUTimer timer;

        public:
            /// @brief [FP64] Solve the general eigenvalue problem, FC = SCe 
            /// @param Fock Fock Matrix
            /// @param Overlap Overlap Matrix
            /// @param orbitalEnergies orbitale Energies as eigenvalues
            virtual int Solve(T* Fock, const T* Overlap, T* orbitalEnergies) override;

            virtual void GetDensity(const T* focc, T* Density) override;

            virtual void GetDensity(const T* coeff, const T* focc, T* Density) override;

            cuSolverSYGVD(const int ndim, size_t coeff);
            ~cuSolverSYGVD();
            
            
    };
} // namespace cusolverwrap
#endif