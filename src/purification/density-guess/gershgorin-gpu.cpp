#include "guesses.hpp"
#include <algorithm>
namespace Purification
{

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
        Fock.copy2host(*cudart_);
        cudart_->synchronize();

        Vector<double> diag_ = Fock.get_diagonal();
        Vector<double> off_diag_(diag_.size(), 0.0);
        Vector<double> one_v(n, 1.0);

        Fock.set_diagonal(off_diag_);
        flevel_ = diag_.sum();

        cpuBLAS::SymMatrixVectorProduct(Fock, one_v, off_diag_);

        Fock.set_diagonal(diag_);
        cpuBLAS::AddVectors(-1.0, off_diag_, diag_);
        fmin_ = *std::min_element(diag_.begin(), diag_.end());

        cpuBLAS::AddVectors(2.0, off_diag_, diag_);
        fmax_ = *std::max_element(diag_.begin(), diag_.end());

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
    
        // now add diagonal shift term
        for (size_t i = 0; i < Fock.shape().first; i++)
        {
            Fock(i, i) -= tmp1;
        }
        Fock.copy2device(*cudart_);

        gpuBLAS::CopyVectors(*cudart_, Fock, Dens);

        // this is b2*(tmp1*I  + flevel_*I  -  H), with b1 = b2*tmp1 - with sign inversal;
        gpuBLAS::ScaleVector(*cudart_, -1.0 * b2, Dens);
    }

}