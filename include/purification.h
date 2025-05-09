/** \file    purification.h *
 *
 * \brief   Class and helper functions for density matrix purification
 *
 * \details This file contains the density matrix purification class
 *          and helper functions (turn Fock matrix into a density matrix
 *          guess.
 *          It can perform the purification on the CPU and GPU (single and double precision).
 *
 * \author  Christoph Bannwarth, Pit Steinbach
 *
 * \date    22/05/2020
 *
 */

#ifndef PURIFICATION_H_
#define PURIFICATION_H_
#include <cstddef>
#include <cstdint>
#include "context.h"


typedef std::size_t size_t;
typedef std::int32_t int32_t;

// 2nd order, 3rd order or 4th order purification
enum PurificationMethod
{
    PURIFICATION_TYPE_NONE = 0,
    PURIFICATION_TYPE_SP2 = 2,
    PURIFICATION_TYPE_SP2_ACC = 12,
    PURIFICATION_TYPE_MCWEENEY = 3,
    PURIFICATION_TYPE_TRS4 = 4
};

enum PurificationRunmode
{
    PURIFICATION_RUN_DEFAULT = 0,
    PURIFICATION_RUN_CPU = 1,
    PURIFICATION_RUN_GPU = 2
};

enum PurificationPrecision
{
    PURIFICATION_PRECISION_MIXED = 0,
    PURIFICATION_PRECISION_FP64 = 1,
    PURIFICATION_PRECISION_FP32 = 2
};


// forward declaration

/// \namespace Purification
///
/// \brief Contains functions related to density matrix builds based on a Fock matrix
///
#ifdef __cplusplus
namespace Purification
{
#endif
    
    class DensityPurifierBase;
    #ifdef __cplusplus
    using Context = Context::Context;
    #else
    typedef struct Context Context;
    #endif
    /////////////////////////////////////////////////
    /// \fn DensityPurifierBase PurifySetupFock(const size_t nmo, const double thrPP, const size_t maxit,
    // const int PurificationType=PURIFICATION_TYPE_TC2, const int PurificationMode=PURIFICATION_RUN_DEFAULT,
    // const int PurificationPrecision=PURIFICATION_PRECISION_MIXED, size_t printlevel=0);
    /// \brief    Performs the setup of a purificatin model, the number of mos, the threshold, maximum number of
    ///           MatrixMatrix multiplication, the type of purification model, the desired runmode and numerical precision
    //            are enetred.
    ///
    /// \details  The abstract base class is populated with the desired implementation and precision and a pointer to it
    ///           is returned this pointer is used in every subsequent library call.
    ///
    /// \param[in] nmo              : number of MOs
    /// \param[in] thrPP            : threshold for purification iterative loop
    /// \param[in] maxit            : maximal number of matrix matrix multiplictaions in iterative loop
    /// \param[in] PurificationType : which Purification will be run? TC2 or TRS4 or McWeeney(default)
    /// \param[in] PurificationMode : run on CPU, GPU or decide depending on size (default)
    /// \param[in] PurificationPrecision : single, double or mixed
    /// \param[in] printlevel       : the desired print level, 0 = silent, 1 mainly setup information and number of iterations needed,
    ///                               2 detailed timing
    /////////////////////////////////////////////////
    extern "C" DensityPurifierBase *SetupPurification(Context* ctx, 
                                                    const size_t nmo,
                                                    const PurificationMethod Type = PURIFICATION_TYPE_SP2,
                                                    const PurificationRunmode Mode = PURIFICATION_RUN_DEFAULT,
                                                    const PurificationPrecision Precision = PURIFICATION_PRECISION_MIXED);

    /////////////////////////////////////////////////
    /// \fn void SetTranformationMatrix(DensityPurifierBase* ptr,const double* X);
    ///
    /// \brief Initial density matrix guess generation, but in nonorthogonal basis
    ///
    /// \param[inout] ptr          : Pointer to the PurifierObject
    /// \param[in] X               : Transformation Matrix to transform from orthogonal basis and back
    /////////////////////////////////////////////////
    extern "C" void SetTransformationMatrix(Context* ctx,
                                            DensityPurifierBase *ptr,
                                            const double *X);

    extern "C" void SetOrbitalEnergiesMatrix(Context* ctx,
                                             DensityPurifierBase *ptr,
                                             const double *oen);

    /////////////////////////////////////////////////
    /// \fn void GetDensityAO(DensityPurifierBase* ptr, const double* F, double* D, const double elnum)
    ///
    /// \brief To Density Matrix purification and return Density, all Matrices in AO basis, transformation Matrix needed
    ///
    /// \param[inout] ptr          : Pointer to the PurifierObject
    /// \param[in] F               : Fock Matrix in AO basis
    /// \param[out] D              : Density Matrix in AO basis
    /// \param[in] elnum           : Number of electrons
    ///////////////////////////////////////////////
    extern "C" void GetDensityAO(Context* ctx,   
                                 DensityPurifierBase *ptr,
                                 const double *F,
                                 double *D,
                                 const double elnum);
    
    /// to be done
    extern "C" void GetDensityMO(Context* ctx, 
                                 DensityPurifierBase *ptr,
                                 const double *F,
                                 double *D,
                                 const double elnum);

    extern "C" void GetEnergyWDensityAO(Context* ctx, 
                                        DensityPurifierBase *ptr,
                                        const double *Fock,
                                        double *Dens,
                                        double *WDens);

     extern "C" void Reset(DensityPurifierBase *ptr);

    /////////////////////////////////////////////////
    /// \fn void DeletePointer(DensityPurifierBase* ptr)
    ///
    /// \brief delete purifier object
    ///
    /// \param[inout] ptr          : Pointer to the PurifierObject
    ///////////////////////////////////////////////
    extern "C" void DeletePurification(DensityPurifierBase *ptr);
#ifdef __cplusplus
} // namespace Purification
#endif
#endif
