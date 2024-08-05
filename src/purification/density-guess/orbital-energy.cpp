#include "guesses.hpp"
#include "../base.hpp"

namespace Purification
{

    void OrbitalEnergyGuess::GetOrbitalEnergies(Vector<double>& oen)
    {
        oen_ = std::move(oen); 
    };

    ///@brief Set fmax_, fmin_
    void OrbitalEnergyGuess::GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, DensityPurifierBase* base)
    {
        elnum_ = base->elnum_;
        fmin_ = oen_[0];
        fmax_ = oen_[oen_.size()-1];
        homo_ = oen_[elnum_-1];
        lumo_ = oen_[elnum_];
        flevel_ = 0.7*(lumo_-homo_)+ homo_;
        this->GetDensityGuess(F, Dens, elnum_);
    };

    /// @brief Generate Density guess based on Gershgorins model
    /// @details initial guess, such that FP - PF =0
    //      The polynomials of ptr, which occur during purification, preserve that
    //      property of the density matrix, while becoming more pure (or idempotent)
    //      we use the guess  from 10.1063/1.4943213
    /// @param Fock : Fock Matrix Object
    /// @param Dens : Density Matrix object
    void OrbitalEnergyGuess::GetDensityGuess(Matrix<double> &Fock, Matrix<double> &Dens, double elnum)
    {
        //std::cout << fmin_ << " " << fmax_ << " " << flevel_ << std::endl;

        Vector<double> diag = Fock.get_diagonal();
        //diag.print();
        Vector<double> unit = Vector<double>(diag.size(), fmax_);

        cpuBLAS::AddVectors(-1.0, diag, unit);

        Fock.set_diagonal(unit);

        cpuBLAS::ScaleVector(1/(fmax_-fmin_), Fock);
        cpuBLAS::CopyVectors(Fock, Dens);
        //Dens.print();
    };


} // namespace Purification

