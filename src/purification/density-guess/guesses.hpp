#pragma once
#include "../tcgmblas_wrap.hpp"

namespace Purification
{

    class DensityPurifierBase;
    class SP2NiklassonAccelerated;

    class DMPDensityGuess
    {

        protected:
            double elnum_ = 0.0;
            double flevel_ = 0.0;
            double fmax_ = 0.0;
            double fmin_ = 0.0;
            std::shared_ptr<BLASRuntime> blas_rt_;
            size_t ndim_;
        public:
            DMPDensityGuess(size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt);
            virtual ~DMPDensityGuess();
            double GetFMax() {return fmax_;};
            double GetFMin() {return fmin_;};
            double GetGap() {return fmax_-fmin_+ 1.0e-10;}

        public:
            virtual void GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, DensityPurifierBase* base) = 0;
            virtual void GetOrbitalEnergies(Vector<double>& oen) = 0;
    };

    class Gershgorin : public DMPDensityGuess
    {
        friend class SP2NiklassonAccelerated;
        public:
            Gershgorin(size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt) : 
            DMPDensityGuess(ndim, blas_rt), diag_{ndim}, off_diag_{ndim, 0.0}, one_v{ndim, 1.0}  {};
            virtual ~Gershgorin() {};
            void GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, DensityPurifierBase* base) override;
            void GetOrbitalEnergies(Vector<double>& oen) {};
        private:
            virtual void GetDensityGuess(Matrix<double> &Fock, Matrix<double> &Dens, double elnum);
            void GetDensityGuessNiklasson(Matrix<double> &Fock, Matrix<double> &Dens, double elnum);
            virtual void GetBoundsGershgorin(Matrix<double> &Fock);
        protected: 
            Vector<double> diag_;
            Vector<double> off_diag_;
            Vector<double> one_v;
            
    };

    class GershgorinGPU : public Gershgorin
    {
        public:
            GershgorinGPU(size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt) : Gershgorin(ndim, blas_rt) {cudart_ = std::dynamic_pointer_cast<CudaRuntime>(blas_rt);};
            virtual ~GershgorinGPU() {};
            
        private:
            std::shared_ptr<CudaRuntime> cudart_;
            virtual void GetDensityGuess(Matrix<double> &Fock, Matrix<double> &Dens, double elnum) ;
            virtual void GetBoundsGershgorin(Matrix<double> &Fock) ;
            
    };


    class OrbitalEnergyGuess : public DMPDensityGuess
    {  
        friend class SP2NiklassonAccelerated;

        protected:
            Vector<double> oen_;
            double homo_ = 0;
            double lumo_ = 0;

        public:
            OrbitalEnergyGuess(size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt) : DMPDensityGuess(ndim, blas_rt) {};
            virtual ~OrbitalEnergyGuess() {};

        public:
            void GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, DensityPurifierBase* base) override;
            void GetOrbitalEnergies(Vector<double>& oen) override;

        protected:
            virtual void GetDensityGuess(Matrix<double> &Fock, Matrix<double> &Dens, double elnum);

    };
    
} // namespace Purification
