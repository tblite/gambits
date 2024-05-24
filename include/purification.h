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
typedef std::size_t size_t;

// 2nd order, 3rd order or 4th order purification
#define PURIFICATION_TYPE_NONE 0 // noe - use diag in SCF
#define PURIFICATION_TYPE_TC2  2
#define PURIFICATION_TYPE_MCWEENEY 3
#define PURIFICATION_TYPE_TRS4 4


// allocate memory for the passed back matrix (option NONE) or use the memory provided
#define PURIFICATION_IO_HOST_FP64   0
#define PURIFICATION_IO_DEVICE_FP64 1
#define PURIFICATION_IO_HOST_FP32   2
#define PURIFICATION_IO_DEVICE_FP32 3

#define PURIFICATION_RUN_DEFAULT 0 // switches 
#define PURIFICATION_RUN_CPU     1 
#define PURIFICATION_RUN_GPU     2

#define PURIFICATION_PRECISION_MIXED           0 // default
#define PURIFICATION_PRECISION_FP64            1
#define PURIFICATION_PRECISION_FP32            2
#define PURIFICATION_PRECISION_APPROX_FP64_ON2 3 // does double precision, but computes only terms that scale as O(N^2) or less (based on diagonal-off-diagonal split)



//forward declaration


/// \namespace Purification
///
/// \brief Contains functions related to density matrix builds based on a Fock matrix
///
namespace Purification
{
  class DensityPurifierBase;
  /////////////////////////////////////////////////
  /// \fn void PurifyFock(const int PurificationType,const size_t nmo, const double ElNum, 
  ///                     const double thrPP, const double* Fock, double* Dens);
  /// \brief    Takes Fock matrix (in orthogonal basis) and gives back the corresponding 
  ///           idempotent density matrix
  ///
  /// \details  Prepares gctial density matrix guess from Fock matrix using Gershgorin 
  ///           bounds and purifies it (using DensityPurifier class).
  ///
  /// \param[in] nmo              : Fock matrix dimension (# of molecular orbitals)
  /// \param[in] ElNum            : electron number
  /// \param[in] thrPP            : threshold for purification
  /// \param[in] Fock             : Fock matrix (orthogonal basis)
  /// \param[out] Dens            : density matrix 
  /// \param[in] PurificationType : which Purification will be run? TC2 or TRS4 (default)
  /// \param[in] PurificationMode : run on CPU, GPU or decide depending on size (default)
  /// \param[in] PurificationPrecision : single, double or mixed
  /////////////////////////////////////////////////
  extern "C" DensityPurifierBase* PurifyFockSetup(const size_t nmo, 
                  const double thrPP,
                  const size_t maxit, 
                  const int PurificationType=PURIFICATION_TYPE_TC2,
                  const int PurificationMode=PURIFICATION_RUN_DEFAULT,
                  const int PurificationPrecision=PURIFICATION_PRECISION_MIXED,
                  size_t printlevel=0); 

  /////////////////////////////////////////////////
  /// \fn void GetBoundsGershgorin(const size_t n, const double* H, double& cpot, 
  ///                              double& hmax, double& hmin);
  ///
  /// \brief This estimates the max and min eigenvalues of matrix H using Gershgorin's circle theorem 
  ///
  /// \param[in] n                : Fock matrix dimension 
  /// \param[in] H                : Fock matrix (orthogonal basis)
  /// \param[out] cpot            : chemical potential estimate
  /// \param[out] hmax            : maximum Fock eigenvalue estimate
  /// \param[out] hmin            : minimum Fock eigenvalue estimate
  /////////////////////////////////////////////////
  extern "C" void GetBoundsGershgorin(const size_t n, 
                           const double* H, 
                           double& cpot, 
                           double& hmax, 
                           double& hmin);
  /////////////////////////////////////////////////
  /// \fn void GetDensityGuess(const size_t nmo, const double EFermi, const double Fmax, const double Fmin,
  ///                          const double elnum, const double* Fock, double* Dens);
  ///
  /// \brief Creates an gctial guess for the density that commutes with the Fock matrix (orthogonal matrix)
  ///
  /// \details Requires Fermi-level, max/min eigenvalue estimates to be given 
  ///
  /// \param[in] nmo             : Fock matrix dimension 
  /// \param[in] EFermi          : chemical potential estimate
  /// \param[in] Fmax            : maximum Fock eigenvalue estimate
  /// \param[in] Fmin            : mgcmum Fock eigenvalue estimate
  /// \param[in] elnum           : electron number contained in the density matrix
  /// \param[out] Dens           : density matrix guess
  /////////////////////////////////////////////////
  extern "C" void GetDensityGuess(const size_t nmo, 
                       const double EFermi, 
                       const double Fmax, 
                       const double Fmin, 
                       const double elnum, 
                       const double* Fock, 
                       double* Dens);

  /////////////////////////////////////////////////
  /// \fn void GetDensityGuessAO(const size_t nao, const double elnum, const double* Fock, const double *Ovlp, double* Dens);
  ///
  /// \brief Initial density matrix guess generation, but in nonorthogonal basis
  ///
  /// \param[in] nao             : Fock matrix dimension (nonorthogonal basis)
  /// \param[in] elnum           : electron number contained in the density matrix
  /// \param[in] Fock            : Fock matrix in the nonorthogonal basis
  /// \param[in] Ovlp            : Overlap matrix
  /// \param[out] Dens           : density matrix guess (nonorthogonal basis)
  /////////////////////////////////////////////////
  extern "C" void GetDensityGuesAO(const size_t nao, 
                         const double elnum, 
                         const double* Fock, 
                         const double *Ovlp, 
                         double* Dens);

  /////////////////////////////////////////////////
  /// \fn void SetTranformationMatrix(DensityPurifierBase* ptr,const double* X);
  ///
  /// \brief Initial density matrix guess generation, but in nonorthogonal basis
  ///
  /// \param[inout] ptr          : Pointer to the PurifierObject
  /// \param[in] X               : Transformation Matrix to transform from orthogonal basis and back
  /////////////////////////////////////////////////
  extern "C" void SetTransformationMatrix(DensityPurifierBase* ptr,
                                         const double* X);

  extern "C" void GetDensityAO(DensityPurifierBase* ptr,
                             const double* F,
                             double* D,
                             const double elnum);

  extern "C" void GetDensityMO(DensityPurifierBase* ptr,
                               const double* F,
                               double* D,
                               const double elnum);

  extern "C" void DeletePointer(DensityPurifierBase* ptr);
                                    

} // namespace Puriification
#endif
