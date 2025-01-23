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

            using MyMatrix = TensorFactory<gpuBLAS::gpu_BLAS>::Matrix<T>;
            //Runtimes
            CudaRuntime cudart_;
            cuSolverRuntime cusolvRT_;
            
            template<typename U> 
            using MyVector = TensorFactory<gpuBLAS::gpu_BLAS>::Vector<U>;

            //what type of eigenvalue problem do we solve
            cusolverEigType_t itype_ = CUSOLVER_EIG_TYPE_1;     // A*x = (lambda)*B*x
            cusolverEigMode_t jobz_ = CUSOLVER_EIG_MODE_VECTOR; // compute eigenvalues and eigenvectors.
            cublasFillMode_t uplo_ = CUBLAS_FILL_MODE_LOWER;
            
            int lwork_ = 0;
            MyVector<T> work_;
            MyVector<int> info_;
            const int ndim_;
            //Save Fock Matrix afterwards, coefficients
            MyMatrix Fock_;
            MyMatrix Overlap_;
            MyMatrix oen_;
            MyMatrix scratch_;
            MyMatrix Dens_;
            MyVector<T> focc_;

            void prep_(T* Fock, T* Overlap, T* OEnergies);
            void solve_(T* Fock, T* Overlap, T* OEnergies);

            CPUTimer timer;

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