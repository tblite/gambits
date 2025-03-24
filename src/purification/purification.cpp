
#include "purification.h"
#include "lahva_wrap.hpp"
#include "base.hpp"
#include "../utils/context.hpp"

#include <stdio.h>
#include <cstring>
#include <type_traits>
#include <algorithm>

using namespace context;
/// \namespace Purification
/// \brief Purification routines
namespace Purification
{

    /// @brief Setup Purification model
    /// @param nmo : number of MOs
    /// @param thrPP : threshold for purification condition Tr(P) - Tr(PP) <= thrPP
    /// @param maxit : maximum number of matrix-matrix multiplications in iterative build
    /// @param PurificationType : Purification model to be used TC2, TRS4 or McWenney
    /// @param PurificationMode : Runmode to be used : GPU, CPU or default (choose based on nmo)
    /// @param PurificationPrecision : Numerical precisin to be used
    /// @param printlevel : printlevel for the library
    /// @return : Pointer to the instatantiated class
    DensityPurifierBase *PurifyFockSetup(Context* ctx,
                                         const size_t nmo, const PurificationMethod PurificationType, 
                                         const PurificationRunmode PurificationMode, const PurificationPrecision Precision)
    {
        DensityPurifierBase *ptr;
        PurificationMethod nP = PurificationType;
        // Check for correct method enum
        //if (nP <= 1 or nP > 4)
        //{
            //throw std::runtime_error("Incorrect purification method.");
        //}

        // If default runmode is given than chosse where to run based on size of the problem
        PurificationRunmode igpu;
        if (PurificationMode == PURIFICATION_RUN_DEFAULT)
        {
            if (nmo < 720)
                igpu = PURIFICATION_RUN_CPU;
            else
                igpu = PURIFICATION_RUN_GPU;
        }
        else
            igpu = PurificationMode;

        // create pointer based on runmode and precision
        switch(igpu)
        {
            case(PURIFICATION_RUN_CPU):
                ptr = new DensityPurifier<cpuBLAS::cpu_BLAS>(nmo, PurificationType, Precision);
                break;
            case(PURIFICATION_RUN_GPU):
#ifdef _CUDA
                ptr = new DensityPurifier<gpuBLAS::gpu_BLAS>(nmo, PurificationType, Precision);
                break;
#else
                ctx->error("Compiled without GPU off-load capability.");
#endif
        }
        
        // Create context object within method object
        ptr->ctx = ctx;
        // return pointer to method object
        return ptr;
    }

    /// @brief Set transformation Matrix for AO/MO Transform to ptr
    /// @param ptr : Pointer to Class storing X
    /// @param X : pointer to transformation Matrix
    void SetTransformationMatrix(Context* ctx, DensityPurifierBase *ptr, const double *X)
    {
        ptr->SetTransformation(X);
    }

    /// @brief Set eigenvalues of the Fockian to the internal variable
    /// @param ptr : Pointer to Class storing oen_
    /// @param oen : pointer to transformation Matrix
    void SetOrbitalEnergiesMatrix(Context* ctx, DensityPurifierBase *ptr, const double *oen)
    {
        ptr->SetOrbitalEnergies(oen);
    }

    /// @brief Build density based on Fock Matrix in AO basis
    /// @param ptr : pointer to model class
    /// @param Fock : Fock Matrix in AO basis
    /// @param Dens : Denisty Matrix returned in AO basis
    /// @param ElNum : number of electron in system
    void GetDensityAO(Context* ctx, DensityPurifierBase *ptr, const double *Fock, double *Dens, const double ElNum, int32_t* info)
    {
        ptr->GetDensityAO(Fock, Dens, ElNum, info);
    }

    void Reset(DensityPurifierBase *ptr)
    {
        ptr->Reset();
    }

    void GetDensityMO(Context* ctx, DensityPurifierBase *ptr, const double *Fock, double *Dens, const double ElNum)
    {
        ctx->message("Not implemented yet.");
    }

    void GetEnergyWDensityAO(Context* ctx, DensityPurifierBase *ptr, const double* F, double *D, double* WD)
    {
        ptr->GetGrad(F, D, WD);
    }

    void DeletePointer(DensityPurifierBase *ptr)
    {
        delete ptr;
    };


} // namespace Purification
