#pragma once
#include "../lahva_wrap.hpp"

namespace Purification
{

    class DensityPurifierBase;
    template<typename blas_impl>
    class SP2NiklassonAccelerated;

    template<typename blas_impl>
    class DMPDensityGuess
    {
        public:
            using Run = typename TensorFactory<blas_impl>::RunTime;
            template<typename U>
            using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;
            template<typename U>
            using Vector = typename TensorFactory<blas_impl>::template Vector<U>;
        protected:
            double elnum_ = 0.0;
            double flevel_ = 0.0;
            double fmax_ = 0.0;
            double fmin_ = 0.0;
            std::shared_ptr<Run> blas_rt_;
            size_t ndim_;
        public:
            DMPDensityGuess(size_t ndim, std::shared_ptr<Run>& blas_rt);
            virtual ~DMPDensityGuess();
            double GetFMax() {return fmax_;};
            double GetFMin() {return fmin_;};
            double GetGap() {return fmax_-fmin_+ 1.0e-10;}
        protected: 
            Vector<double> diag_;
            Vector<double> off_diag_;
            Vector<double> one_v;
        public:
            virtual void GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, DensityPurifierBase* base) = 0;
            virtual void GetOrbitalEnergies(Vector<double>& oen) = 0;
    };

    class Gershgorin : public DMPDensityGuess<cpuBLAS::cpu_BLAS>
    {
        friend class SP2NiklassonAccelerated<cpuBLAS::cpu_BLAS>;
   
        public:
            Gershgorin(size_t ndim, std::shared_ptr<CPURuntime>& blas_rt) : 
            DMPDensityGuess<cpuBLAS::cpu_BLAS>(ndim, blas_rt), Fock_tmp{Shape(ndim, ndim)}  {};
            virtual ~Gershgorin() {};
            void GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, DensityPurifierBase* base) override;
            void GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, int elnum)
            {
                GetBoundsGershgorin(F);
                elnum_ = elnum;
                GetDensityGuess(F, Dens, elnum);
            };
            void GetOrbitalEnergies(Vector<double>& oen) override {};
        private:
            Matrix<double> Fock_tmp;
            virtual void GetDensityGuess(Matrix<double> &Fock, Matrix<double> &Dens, double elnum);
            void GetDensityGuessNiklasson(Matrix<double> &Fock, Matrix<double> &Dens, double elnum);
            virtual void GetBoundsGershgorin(Matrix<double> &Fock);
        
            
    };
#ifdef _CUDA
    class GershgorinGPU :  public DMPDensityGuess<gpuBLAS::gpu_BLAS>
    {
        public:
            GershgorinGPU(size_t ndim, std::shared_ptr<CudaRuntime>& blas_rt) : DMPDensityGuess<gpuBLAS::gpu_BLAS>(ndim, blas_rt), Fock_tmp{Shape(ndim, ndim), *blas_rt}, scratch_(blas_rt->gridSize(ndim, 1)) {cudart_ = blas_rt;};
            virtual ~GershgorinGPU() {};
            void GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, DensityPurifierBase* base) override;
            void GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, int elnum)
            {
                GetBoundsGershgorin(F);
                elnum_ = elnum;
                GetDensityGuess(F, Dens, elnum);
            };
            void GetOrbitalEnergies(Vector<double>& oen) override{}; 
        private:
            Matrix<double> Fock_tmp;
            Vector<double> scratch_;
            std::shared_ptr<CudaRuntime> cudart_;
            virtual void GetDensityGuess(Matrix<double> &Fock, Matrix<double> &Dens, double elnum) ;
            virtual void GetBoundsGershgorin(Matrix<double> &Fock) ;
            
    };
#endif

    class OrbitalEnergyGuess : public DMPDensityGuess<cpuBLAS::cpu_BLAS>
    {  
        friend class SP2NiklassonAccelerated<cpuBLAS::cpu_BLAS>;

        protected:
            Vector<double> oen_;
            double homo_ = 0;
            double lumo_ = 0;

        public:
            OrbitalEnergyGuess(size_t ndim, std::shared_ptr<CPURuntime>& blas_rt) : DMPDensityGuess<cpuBLAS::cpu_BLAS>(ndim, blas_rt) {};
            virtual ~OrbitalEnergyGuess() {};

        public:
            void GetInitialDensity(Matrix<double>& F, Matrix<double>& Dens, DensityPurifierBase* base) override;
            void GetOrbitalEnergies(Vector<double>& oen) override;

        protected:
            virtual void GetDensityGuess(Matrix<double> &Fock, Matrix<double> &Dens, double elnum);

    };
    
} // namespace Purification
