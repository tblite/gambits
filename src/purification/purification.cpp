/* \file    purification.cpp */
/* \brief   Class and helper functions for density matrix purification
 * \details This file contains the density matrix purification class
 *          and helper functions (turn Fock matrix into a density matrix
 *          guess.
 *          It can perform the purification on the CPU and GPU (single and double precision).
 * \author  Christoph Bannwarth
 * \date    22/05/2020
 *
 */

#include "purification.h"
#include "tcgmblas_wrap.hpp"
#include "base.hpp"

#include <stdio.h>
#include <cstring>

#include <algorithm>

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
    DensityPurifierBase *PurifyFockSetup(const size_t nmo, const double thrPP, const size_t maxit,
                                         const PurificationMethod PurificationType, const PurificationRunmode PurificationMode, const PurificationPrecision Precision, size_t printlevel)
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
        ptr = new DensityPurifierBase(nmo, PurificationType, igpu, Precision);
        // Create context object within method object
        ptr->AddEntryTimer("Create Context.");
        ptr->ctx = new Context(printlevel, maxit, thrPP);
        ptr->StopTimer();
        // return pointer to method object
        return ptr;
    }

    /// @brief Set transformation Matrix for AO/MO Transform to ptr
    /// @param ptr : Pointer to Class storing X
    /// @param X : pointer to transformation Matrix
    void SetTransformationMatrix(DensityPurifierBase *ptr, const double *X)
    {
        ptr->SetTransformation(X);
    }

    /// @brief Set eigenvalues of the Fockian to the internal variable
    /// @param ptr : Pointer to Class storing oen_
    /// @param oen : pointer to transformation Matrix
    void SetOrbitalEnergiesMatrix(DensityPurifierBase *ptr, const double *oen)
    {
        ptr->SetOrbitalEnergies(oen);
    }

    /// @brief Build density based on Fock Matrix in AO basis
    /// @param ptr : pointer to model class
    /// @param Fock : Fock Matrix in AO basis
    /// @param Dens : Denisty Matrix returned in AO basis
    /// @param ElNum : number of electron in system
    void GetDensityAO(DensityPurifierBase *ptr, const double *Fock, double *Dens, const double ElNum)
    {

        if (ptr->ctx->prlevel > 0)
            printf("Number of electrons: %f \n", ElNum);
        ptr->SetElNum(ElNum);
        // create Matrix objects based on given pointers for convenience
        Matrix<double> D(ptr->getShape(), Dens, false);
        ptr->SetFock(Fock); 
        // Transform Fock matrix to MO basis
        ptr->TransformAO2MO();

        //Get initial guess Density 
        ptr->GetInitialDensity(D);
        // Set Density Guess to method class and potentially transfer to GPU
        ptr->SetDensity(D);

        // Purify the density
        int nmatmul;
        nmatmul = ptr->Purify();

        // Check if the purifcation converged within the given iterations
        if ((nmatmul) < ptr->ctx->maxiter)
        {
            if (ptr->ctx->prlevel > 0)
                ptr->ctx->message("| Density matrix purification finished after a total of " + std::to_string(nmatmul) + " matrix multiplies\n");
        }
        else
        {
            if (ptr->ctx->prlevel > 0)
                ptr->ctx->error("| Density matrix not purified within a total of "+std::to_string(nmatmul)+" matrix multiplies\n");
        }

        // Retrieve Density Matrix from method object
        ptr->GetDensity(D);
        // Transform Density to AO basis
        ptr->TransformMO2AO(D);

        if (ptr->ctx->prlevel > 1)
            ptr->printTimings();
    }

    void GetDensityMO(DensityPurifierBase *ptr, const double *Fock, double *Dens, const double ElNum)
    {
    }

    void GetEnergyWDensityAO(DensityPurifierBase *ptr, const double* F, const double *D, double* WD)
    {
        Matrix<double> Fock(ptr->getShape(), F);
        Matrix<double> Dens(ptr->getShape(), D);
        Matrix<double> WDens(ptr->getShape(), WD, false);
        

        ptr->GetEnergyWeightedDensity(Fock, Dens, WDens);
    }

    void DeletePointer(DensityPurifierBase *ptr)
    {
        delete ptr->ctx;
        delete ptr;
    };

    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  This estimates the max and min eigenvalues of matrix H using
    //  Gershgorin's circle theorem
    //  additionally the estimate for the chemical potential is provided
    //  via mu=tr(H)/N
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  \param[in]   n   : dimension
    //  \param[in]   H   : Fock matrix
    //  \param[out] cpot : chemical potential
    //  \param[out] hmax : estimated maximum eigenvalue
    //  \param[out] hmin : estimated minimum eigenvalue
    void GetBoundsGershgorin(const size_t n, const double *H, double &cpot, double &hmax, double &hmin)
    {
        // set initial values  to something large
        hmin = 9.0e50;
        hmax = -9.0e50;
        cpot = 0.0e0;

        Matrix<double> Fock(Shape(n, n), H);

        Vector<double> diag_ = Fock.get_diagonal();
        Vector<double> off_diag_(diag_.size(), 0.0);
        Vector<double> one_v(n, 1.0);

        Fock.set_diagonal(off_diag_);
        cpot = diag_.sum();

        cpuBLAS::SymMatrixVectorProduct(Fock, one_v, off_diag_);

        Fock.set_diagonal(diag_);
        cpuBLAS::AddVectors(-1.0, off_diag_, diag_);
        hmin = *std::min_element(diag_.begin(), diag_.end());

        cpuBLAS::AddVectors(2.0, off_diag_, diag_);
        hmax = *std::max_element(diag_.begin(), diag_.end());

        double nfloat = (double)n;
        cpot /= nfloat; // estimate of chemical potential
    }

    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //      initial guess, such that
    //      FP - PF =0
    //      The polynomials of ptr, which occur during purification, preserve that
    //      property of the density matrix, while becoming more pure (or idempotent)
    //      we use the guess  from 10.1063/1.4943213
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  \param[in]   nmo   : ndim
    //  \param[in]  EFermi : Fermi level
    //  \param[in]  Fmax   : maximum eigenvalue of F
    //  \param[in]  Fmin   : minimum eigenvalue of F
    //  \param[in]  Fock   : Fock matrix
    //  \param[out] Dens   : density matrix guess
    void GetDensityGuess(const size_t nmo, const double EFermi, const double Fmax, const double Fmin, const double elnum, const double *Fock, double *Dens)
    {
        double nfloat = (double)nmo;
        // --- get rescaling factors b1 and b2
        double b1 = elnum / nfloat;
        double tmp1 = Fmax - EFermi;
        double tmp2 = EFermi - Fmin;
        tmp1 = b1 / (tmp1 + 1.0e-12);
        tmp2 = (1.0 - b1) / (tmp2 + 1.0e-12);
        double b2 = (tmp1 < tmp2) ? tmp1 : tmp2;
        b2 += 1.0e-12;
        // --- inital density matrix  -> renormed, reversed Fock matrix
        //    P0 = b1 * I + b2 * (mu * I - H )
        tmp1 = b1 / b2;
        // copy Fock
        cpuBLAS::CopyVectors(nmo * nmo, Fock, Dens);

        tmp1 += EFermi;
        Matrix<double> D(Shape(nmo, nmo), Dens, false);
        // now add diagonal shift term
        for (size_t i = 0; i < nmo; i++)
        {
            D(i, i) -= tmp1;
        }
        // this is b2*(tmp1*I  + EFermi*I  -  H), with b1 = b2*tmp1 - with sign inversal;
        cpuBLAS::ScaleVector(-1.0 * b2, D);
    }

    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //      initial guess as above, but in the AO basis, such that
    //      FDS - SDF =0
    //      requires overlap as input and does Gershgorin estimate internally
    //      we use the guess  from 10.1063/1.4943213
    // cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
    //  \param[in]   nao   : ndim
    //  \param[in]  Fock   : Fock matrix (nonorthogonal AO basis)
    //  \param[in]  Ovlp   : Overlap matrix (nonorthogonal AO basis)
    //  \param[out] Dens   : density matrix guess (nonorthogonal AO basis)
    void GetDensityGuessAO(const size_t nao, const double elnum, const double *Fock, const double *Ovlp, double *Dens)
    {
        double EFermi, Fmax, Fmin;
        EFermi = Fmax = Fmin = 0.0;
        GetBoundsGershgorin(nao, Fock, EFermi, Fmax, Fmin);
        const size_t n2 = nao * nao;
        double nfloat = (double)nao;
        // --- get rescaling factors b1 and b2
        double b1 = elnum / nfloat;
        double tmp1 = Fmax - EFermi;
        double tmp2 = EFermi - Fmin;
        tmp1 = b1 / (tmp1 + 1.0e-12);
        tmp2 = (1.0 - b1) / (tmp2 + 1.0e-12);
        double b2 = (tmp1 < tmp2) ? tmp1 : tmp2;
        b2 += 1.0e-12;
        // --- inital density matrix  -> renormed, reversed Fock matrix
        //    P0 = b1 * I + b2 * (mu * I - H )
        tmp1 = b1 / b2;
        // copy Fock
        cpuBLAS::CopyVectors(n2, Fock, 1, Dens, 1);
        tmp1 += EFermi;
        tmp1 *= (-1.0);
        // now add diagonal shift term in nonorthogonal AO basis
        cpuBLAS::AddVectors(n2, tmp1, Ovlp, 1, Dens, 1);
        // this is b2*(tmp1*I  + EFermi*I  -  H), with b1 = b2*tmp1 - with sign inversal;
        cpuBLAS::ScaleVector(n2, -1.0 * b2, Dens, 1);
    }

} // namespace Purification
