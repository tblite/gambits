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

    //forward declarations
    class DMPSchemeBase;
    class SP2Niklasson;
    class TRS4Niklasson;
    class McWeeney;

    
    class DensityPurifierBase
    {
    public:
        Context *ctx;
        mutable double elnum_ = 0;
        
    protected:
        friend class DMPSchmeBase;
        friend class SP2Niklasson;
        friend class TRS4Niklasson;
        friend class McWeeney;
        //only one schmes is used
        std::shared_ptr<Timer> timer_;
        std::shared_ptr<BLASRuntime> blas_rt_;
        std::unique_ptr<AOMOTransformer> trafo_;
        std::shared_ptr<DMPDensityGuess> guess_;
        std::shared_ptr<PolynomialFactory> poly_;
        std::unique_ptr<DMPSchemeBase> dmp_;
        //guess model to be used
#ifdef _CUDA
        std::shared_ptr<CudaRuntime> cuda_rt_; 
#endif
        // dimensions
        const size_t n_;
        const size_t n2_;

        // information for the type of purification method to be used
        // Transformation Matrix
        Matrix<double> X_;
        Matrix<double> F_; 
        // pointer to timer, populated with CPU or GPU timer
        template<typename blas_impl, typename T>
        void SetScheme(const PurificationMethod PurificationType);

        template<typename blas_impl>
        void SetSchemeMixed(const PurificationMethod PurificationType);

    public:
        /// @brief Constructor for base class
        /// @param ndim : dimension = nmo
        /// @param nP : maximal exponent of Density Matrix needed
        DensityPurifierBase(const size_t ndim, const PurificationMethod, const PurificationRunmode, const PurificationPrecision PurificationPrecision);

        /// @brief destructor of virtual base class
        /// if X has been allocated on the GPU it has to be released before cuda Session is closed.
        virtual ~DensityPurifierBase();

    public:
        /// @brief Run configured purification model
        /// @param elnum : number of eletrons
        /// @return number of matrix-matrix multiplies used
        int Purify();

        /// @brief Set transformation matrix to class variable
        /// @param X
        void SetTransformation(const double *X) ;

        /// @brief Set vector containing eigenvalues of the Fockian
        /// @param oen
        void SetOrbitalEnergies(const double *oen) ;

        /// @brief print the timings
        void printTimings();

        /// @brief add an etry to teh timer through the class
        /// @param str : Label of timer entry
        void AddEntryTimer(std::string str);

        /// @brief Stop last timer entry
        void StopTimer();

        /// @brief Return the shape of the Density matrices
        /// @return Shape object with density matrix dimensions
        Shape getShape();

        /// pure virtual functions these must be defined in parent classes
    
    public:
        /// @brief Transform Fock Matrix from AO to MO basis on host
        /// @param F : Fock Matrix object
        virtual void TransformAO2MO();

        /// @brief Transform Density from MO to AO basis on host
        /// @param Dens : Density Matrix object
        virtual void TransformMO2AO(Matrix<double> &Dens);

        /// @brief Load Density Matrix guess to member variable
        /// @param Dens : Density Matriox object
        virtual void SetFock(const double *Fock);

        /// @brief Load Density Matrix guess to member variable
        /// @param Dens : Density Matriox object
        virtual void SetDensity(Matrix<double> &Dens);

        /// @brief Get density from memeber variables
        /// @param Dens : Density Matriox object
        virtual void GetDensity(Matrix<double> &Dens);
        
        /// @brief create initial Density based on a guess  
        /// @param F Fockian Matrix
        /// @param Dens Initial guess density
        virtual void GetInitialDensity( Matrix<double>& Dens);

        virtual void SetElNum(const double elnum) {elnum_ = elnum;};

        ///
        virtual void GetEnergyWeightedDensity(Matrix<double>& Fock, Matrix<double>& Dens, Matrix<double>& WDens);
    };

}
#endif