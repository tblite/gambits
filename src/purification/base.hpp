#ifndef TC_PURIFICATION_BASECLASS_HPP
#define TC_PURIFICATION_BASECLASS_HPP

#include "purification.h"
#include "tcgmblas_wrap.hpp"
#include "context/context.hpp"
#include "density-guess/guesses.hpp"
#include "polynomial-factory/base.hpp"
#include "ao-mo-transform/base.hpp"
namespace Purification
{
//#ifdef _CUDA
        //template<typename U>
        //using Matrix = TensorFactory<gpuBLAS::gpu_BLAS>::Matrix<U>;
//#else
        //template<typename U>
        //using Matrix = TensorFactory<cpuBLAS::cpu_BLAS>::Matrix<U>;
//#endif
    class DensityPurifierBase
    {
        public:
            Context *ctx;
            virtual ~DensityPurifierBase() {};
            mutable double elnum_ = 0;

            /// @brief print the timings
            //virtual void printTimings() = 0;
            /// @brief add an etry to teh timer through the class
            /// @param str : Label of timer entry
            virtual void AddEntryTimer(std::string str) = 0;
            /// @brief Stop last timer entry
            virtual void StopTimer() = 0;
            /// @brief Set transformation matrix to class variable
            /// @param X
            virtual void SetTransformation(const double *X) = 0;

            /// @brief Set vector containing eigenvalues of the Fockian
            /// @param oen
            virtual void SetOrbitalEnergies(const double *oen) = 0;

            virtual void GetDensityAO(const double *Fock, double *Dens, const double ElNum, int32_t* info) = 0;
            virtual void GetGrad(const double* F, const double *D, double* WD) = 0;
            virtual void Reset() = 0;
    };



    //forward declarations
    template<typename blas_impl>
    class DMPSchemeBase;
    template<typename blas_impl>
    class SP2Niklasson;
    template<typename blas_impl>
    class TRS4Niklasson;
    template<typename blas_impl>
    class McWeeney;
    
    template <typename blas_impl>
    class DensityPurifier : public DensityPurifierBase
    {
        public:
            using Run = typename TensorFactory<blas_impl>::RunTime;

            template<typename U>
            using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;
            template<typename U>
            using Vector = typename TensorFactory<blas_impl>::template Vector<U>;
    protected:
        friend class DMPSchemeBase<blas_impl>;
        friend class SP2Niklasson<blas_impl>;
        friend class TRS4Niklasson<blas_impl>;
        friend class McWeeney<blas_impl>;
        //only one schmes is used
        std::shared_ptr<Timer> timer_;
        std::shared_ptr<Run> blas_rt_;
        std::unique_ptr<AOMOTransformer<blas_impl>> trafo_;
        std::shared_ptr<DMPDensityGuess<blas_impl>> guess_;
        std::shared_ptr<PolynomialFactory<blas_impl>> poly_;
        std::unique_ptr<DMPSchemeBase<blas_impl>> dmp_;
        //guess model to be used

        // dimensions
        const size_t n_;
        const size_t n2_;


        // information for the type of purification method to be used
        // Transformation Matrix
        double* X_;
        Matrix<double> F_;
        Matrix<double> D_;
        Matrix<double> tmp_grad_;    
        // pointer to timer, populated with CPU or GPU timer
        template<typename T>
        void SetScheme(const PurificationMethod PurificationType);

        void SetSchemeMixed(const PurificationMethod PurificationType);

    public:
        /// @brief Constructor for base class
        /// @param ndim : dimension = nmo
        /// @param nP : maximal exponent of Density Matrix needed
        DensityPurifier(const size_t ndim, const PurificationMethod, const PurificationPrecision PurificationPrecision);

        /// @brief destructor of virtual base class
        /// if X has been allocated on the GPU it has to be released before cuda Session is closed.
        virtual ~DensityPurifier();

    public:

        /// @brief Set transformation matrix to class variable
        /// @param X
        void SetTransformation(const double *X) ;

        /// @brief Set vector containing eigenvalues of the Fockian
        /// @param oen
        void SetOrbitalEnergies(const double *oen) ;

        /// @brief add an etry to teh timer through the class
        /// @param str : Label of timer entry
        void AddEntryTimer(std::string str);

        /// @brief Stop last timer entry
        void StopTimer();

        /// @brief Return the shape of the Density matrices
        /// @return Shape object with density matrix dimensions
        Shape getShape();

        void GetDensityAO(const double *Fock, double *Dens, const double ElNum, int32_t* info) override;
        
        void GetGrad(const double* F, const double *D, double* WD) override;
        
        void Reset() {trafo_->Reset();}
    protected:

        /// @brief Load Density Matrix guess to member variable
        /// @param Dens : Density Matriox object
        virtual void SetFock(const double *Fock);
        /// @brief Load Density Matrix guess to member variable
        /// @param Dens : Density Matriox object
        virtual void GetDens(double *Dens);
    };

}
#endif