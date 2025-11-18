#ifdef _CUDA
#include "guesses.hpp"
#include "../base.hpp"
#include "../polynomial-factory/custom-gpu-kernel/purification_kernels.h"
#include <algorithm>
namespace Purification
{
    using namespace gpuBLAS;
    /// @brief create initial Density based on a guess  
    /// @param F Fockian Matrix
    /// @param Dens Initial guess density
    void GershgorinGPU::GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, DensityPurifierBase* base)
    {
        base->AddEntryTimer("Guess");  
        
        // Estimate Fermi leveland maximal elements in Fock Matrix
        GetBoundsGershgorin(F);
        
        base->StopTimer();
        // Generate Density Guess
        base->AddEntryTimer("Guess");
        GetDensityGuess(F, Dens, base->elnum_);
        base->StopTimer();
    };

    /// @brief Get an estimate of the Fermi level as well as the maximaal and minimal Fock Matrix entry
    /// @details This estimates the max and min eigenvalues of matrix H using Gershgorin's circle theorem
    //  additionally the estimate for the chemical potential is provided via mu=tr(H)/N
    /// @param Fock : Fock Matrix object
    /// @param flevel_ : Fermi Level
    /// @param fmax_ : Maximal Fock Matrix element
    /// @param fmin_  : Minimal Fock Matrix element
    void GershgorinGPU::GetBoundsGershgorin(Matrix<double> &Fock)
    {
        // set initial values  to something large
        fmin_ = 9.0e50;
        fmax_ = -9.0e50;
        flevel_ = 0.0e0;

        size_t n = Fock.shape().first;
        GetDiagonal(*(cudart_), Fock, diag_);
        flevel_ = Sum(*cudart_, diag_, scratch_); 
        CopyVectors(*(cudart_), Fock, Fock_tmp);

        ApplyKernel<double, fabs_gpu<double>>(*(cudart_), Fock_tmp);
        SetDiagonal(*(cudart_), off_diag_, Fock_tmp);

        MatrixVectorProduct(*(cudart_), Fock_tmp, one_v, off_diag_);

        AddVectors(*(cudart_), -1.0, off_diag_, diag_);
        fmin_ = MinElement(*(cudart_), diag_, scratch_);

        AddVectors(*(cudart_), 2.0, off_diag_, diag_);
        fmax_ = MaxElement(*(cudart_), diag_, scratch_);

        ScaleVector((*blas_rt_), 0.0, off_diag_);

        if (cudart_->criticalMem())
        {
            off_diag_.deallocateGPU(*cudart_);
            diag_.deallocateGPU(*cudart_);
            Fock_tmp.deallocateGPU(*cudart_);
        }
        double nfloat = (double)n;
        flevel_ /= nfloat; // estimate of chemical potential
    }

    /// @brief Generate Density guess based on Gershgorins model, copies guess to device
    /// @details initial guess, such that FP - PF =0
    //      The polynomials of ptr, which occur during purification, preserve that
    //      property of the density matrix, while becoming more pure (or idempotent)
    //      we use the guess  from 10.1063/1.4943213
    /// @param elnum : number of electrons
    /// @param Fock : Fock Matrix Object
    /// @param Dens : Density Matrix object
    void GershgorinGPU::GetDensityGuess(Matrix<double> &Fock, Matrix<double> &Dens, double elnum)
    {
        double nfloat = (double)Dens.shape().first;
        // --- get rescaling factors b1 and b2
        double b1 = elnum / nfloat;
        double tmp1 = fmax_ - flevel_;
        double tmp2 = flevel_ - fmin_;
        tmp1 = b1 / (tmp1 + 1.0e-12);
        tmp2 = (1.0 - b1) / (tmp2 + 1.0e-12);
        double b2 = (tmp1 < tmp2) ? tmp1 : tmp2;
        b2 += 1.0e-12;
        // --- inital density matrix  -> renormed, reversed Fock matrix
        //    P0 = b1 * I + b2 * (mu * I - H )
        tmp1 = b1 / b2;
        // copy Fock
       

        tmp1 += flevel_;
        Purification_kernel::ShiftDiagTerm(*cudart_, -tmp1, Fock);

        gpuBLAS::CopyVectors(*cudart_, Fock, Dens);

        gpuBLAS::ScaleVector(*cudart_, (-1.0 * b2), Dens);
        
    }

}
#endif // _CUDA