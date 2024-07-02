#ifndef TC_PURIFICATION_GPUCLASS_BASE_HPP
#define TC_PURIFICATION_GPUCLASS_BASE_HPP

#include "purification.h"
#include "../base.hpp"

namespace Purification
{

    class DensityPurifierGPUBase : public DensityPurifierBase
    {
    protected:
        /// @brief cuda runtime
        CudaRuntime cudart_;
        /// @brief temporary buffer for AO MO transform, stays on device
        Matrix<double> tmp_;
        /// @brief gridSIze for Cuda Kernel calls
        int gridSize_;
        // routines to keep track if polynomials or gamma has been computed in the current iteration already
        // this is intended to improve efficiency (avoid matrix multiplies)

        /// @brief left and right side multiply for symm
        cublasSideMode_t lcu_ = CUBLAS_SIDE_LEFT, rcu_ = CUBLAS_SIDE_RIGHT;
        /// @brief up an low tri matrix enum
        cublasFillMode_t upcu_ = CUBLAS_FILL_MODE_UPPER, locu_ = CUBLAS_FILL_MODE_LOWER;

    public:
        /// @brief Constructor build parent class, initialize cudart, generate tmp Matrix for trafo
        /// @param ndim dimension of Matrix
        /// @param nP exponenet of denisty matrix needed
        DensityPurifierGPUBase(const size_t ndim, int nP) : DensityPurifierBase{ndim, nP}, cudart_{ndim, 6}, tmp_(Shape(ndim, ndim)) {};
        /// @brief Destructor delete context and timer pointers
        virtual ~DensityPurifierGPUBase()
        {
            cudaError_t istat = cudaGetLastError();
            get_cuda_error(istat);
            delete timer_;
            delete ctx;
        };

        /// @brief Perform Fock AO to MO transform on the device
        /// @param F Fock Matrix object
        virtual void TransformAO2MO(Matrix<double> &F) override;

        /// @brief Perform Density MO to AO transform on device
        /// @param Dens Density Matrix object
        virtual void TransformMO2AO(Matrix<double> &Dens) override;
        
        /// @brief Get an estimate of the Fermi level as well as the maximaal and minimal Fock Matrix entry, still on host
        /// @param Fock : Fock Matrix object
        /// @param cpot : Fermi Level
        /// @param hmax : Maximal Fock Matrix element
        /// @param hmin  : Minimal Fock Matrix element 
        // %ToDo currently not on GPU
        virtual void GetBoundsGershgorin(Matrix<double> &Fock, double &cpot, double &hmax, double &hmin) override;

        /// @brief Generate Density guess based on Gershgorins model, copies density to device
        /// @param EFermi : Fermi level
        /// @param Fmax : Maximal Fock Matrix element
        /// @param Fmin : Minimal Fock Matrix element
        /// @param elnum : number of electrons
        /// @param Fock : Fock Matrix Object
        /// @param Dens : Density Matrix object
        virtual void GetDensityGuess(const double EFermi, const double Fmax, const double Fmin, const double elnum, Matrix<double> &Fock, Matrix<double> &Dens) override;

        ///
        virtual void GetEnergyWeightedDensity(Matrix<double>& Fock, Matrix<double>& Dens, Matrix<double>& WDens) override;
    };

}
#endif