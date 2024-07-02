#ifndef TC_PURIFICATION_BASECLASS_HPP
#define TC_PURIFICATION_BASECLASS_HPP

#include "purification.h"
#include "tcgmblas_wrap.hpp"
#include "context.hpp"

namespace Purification
{

    class DensityPurifierBase
    {
    public:
        Context *ctx;

    protected:
        // dimensions
        size_t n_;
        size_t n2_;
        // information for the type of purification method to be used
        int type_ = PURIFICATION_TYPE_NONE;
        bool trs4_ = false;
        // Transformation Matrix
        Matrix<double> X_;
        // pointer to timer, populated with CPU or GPU timer
        Timer *timer_;

        // bools to keep track of if Density multiply is up to date or not
        bool IsPP_ = false, IsP3_ = false, IsP4_ = false, IsGamma_ = false;
        // trace of various Matrices
        double traceP_ = 0, tracePP_ = 0, traceP3_ = 0, traceP4_ = 0, traceF_ = 0, traceG_ = 0;
        // gamma value for TRS4 model
        double gamma_ = 0.0;

    public:
        /// @brief Constructor for base class
        /// @param ndim : dimension = nmo
        /// @param nP : maximal exponent of Density Matrix needed
        DensityPurifierBase(const size_t ndim, int nP) : n_{ndim}, n2_{ndim * ndim},
                                                         X_(Shape(ndim, ndim)), type_{nP}
        {
            if (nP == 4)
                trs4_ = true;
        };

        /// @brief destructor of virtual base class
        /// if X has been allocated on the GPU it has to be released before cuda Session is closed.
        virtual ~DensityPurifierBase() { X_.release_gpu_ptr(); };

    protected:
        // 4th order trace resetting (TRS4) algorithm : passes back the number of purification cycles
        /////////////////////////////////////////////////
        /// \fn size_t PurifyTrs4(const double ElNum,const double thre_idempotency,const int maxit);
        /// \brief purify using Niklasson's 4th order trace resetting purification (TRS4)
        ///        passes back the number of purification cycles
        /// \param[in] ElNum : electron number
        /// \param[in] thre_idempotency : convergence criterion for idempotency
        /// \param[in] maxit : maximum number of iterations
        /////////////////////////////////////////////////
        int PurifyTrs4(const double ElNum, const double thre_idempotency, const int maxit);

        /////////////////////////////////////////////////
        /// \fn size_t PurifyTc2(const double ElNum,const double thre_idempotency,const int maxit);
        /// \brief purify using Niklasson's 2nd order trace correction purification (TC2)
        ///        passes back the number of purification cycles
        /// \param[in] ElNum : electron number
        /// \param[in] thre_idempotency : convergence criterion for idempotency
        /// \param[in] maxit : maximum number of iterations
        /////////////////////////////////////////////////
        int PurifyTc2(const double ElNum, const double thre_idempotency, const int maxit);

        /////////////////////////////////////////////////
        /// \fn size_t PurifyMcWeeney(const double ElNum,const double thre_idempotency,const int maxit);
        /// \brief Do McWeeney Purification
        /// \param[in] ElNum : electron number
        /// \param[in] thre_idempotency : convergence criterion for idempotency
        /// \param[in] maxit : maximum number of iterations
        /////////////////////////////////////////////////
        int PurifyMcWeeney(const double ElNum, const double thre_idempotency, const int maxit);

        /////////////////////////////////////////////////
        /// \fn double GetGamma(const double)
        /// \brief Computes gamma factor for TRS4
        /// \details This actually calls the Matrix multiplies
        ///          and trace calls for P2,P3, and P4
        /// \param[in] elnum : target electron number
        /////////////////////////////////////////////////
        double GetGamma(const double); // get gamma

        // functions implemented in base class
    public:
        /// @brief Run configured purification model
        /// @param elnum : number of eletrons
        /// @return number of matrix-matrix multiplies used
        int Purify(const double elnum)
        {
            if (type_ == PURIFICATION_TYPE_TRS4)
                return this->PurifyTrs4(elnum, ctx->thrPP, ctx->maxiter);
            else if (type_ == PURIFICATION_TYPE_TC2)
                return this->PurifyTc2(elnum, ctx->thrPP, ctx->maxiter);
            else
                return this->PurifyMcWeeney(elnum, ctx->thrPP, ctx->maxiter);
        };
        /// @brief reset a bunch of internal variables in preparation for next SCF cycle.
        void Reset()
        {
            IsPP_ = false;
            IsP3_ = false;
            IsP4_ = false;
            traceP_ = 0;
            tracePP_ = 0;
            traceP3_ = 0;
            traceP4_ = 0;
            IsGamma_ = false;
            gamma_ = 0.0;
        };
        /// @brief Set transformation matrix to class variable
        /// @param X
        void SetTransformation(const double *X) { X_ = std::move(Matrix<double>(Shape(n_, n_), X)); };

        /// @brief print the timings
        void printTimings()
        {
            timer_->print_entries();
        }

        /// @brief add an etry to teh timer through the class
        /// @param str : Label of timer entry
        void AddEntryTimer(std::string str) { timer_->push(str); };

        /// @brief Stop last timer entry
        void StopTimer() { timer_->pop(); };

        /// @brief Return the shape of the Density matrices
        /// @return Shape object with density matrix dimensions
        Shape getShape() { return Shape(n_, n_); };

        /// pure virtual functions these must be defined in parent classes
    protected:
        /////////////////////////////////////////////////
        /// \fn double GetTraceP();
        /// \brief Get trace of current P
        /////////////////////////////////////////////////
        virtual double GetTraceP() = 0;

        /////////////////////////////////////////////////
        /// \fn double GetPP();
        /// \brief compute P*P and return trace
        /////////////////////////////////////////////////
        virtual double GetPP() = 0; // compute P*P     (+trace)

        /////////////////////////////////////////////////
        /// \fn double GetP3();
        /// \brief compute P*P*P and return trace
        /// \details forces GetPP(), if P*P is not available
        /////////////////////////////////////////////////
        virtual double GetP3() = 0; // compute P*P*P   (+trace)

        /////////////////////////////////////////////////
        /// \fn double GetP4();
        /// \brief compute P*P*P*P and return trace
        /// \details forces GetPP(), if P*P is not available
        /////////////////////////////////////////////////
        virtual double GetP4() = 0; // compute P*P*P*P (+trace)

        // update routines (return the trace)
        /////////////////////////////////////////////////
        /// \fn RaiseOccup2()
        /// \brief updates P (raising occupation) and returns new traceP
        /// \details update as: P=2P-P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double RaiseOccup2() = 0;

        /////////////////////////////////////////////////
        /// \fn LowerOccup2()
        /// \brief updates P (lowering occupation) and returns new traceP
        /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double LowerOccup2() = 0;

        /////////////////////////////////////////////////
        /// \fn MixedStepTRS4()
        /// \brief updates P (exactly setting occupation) and returns new traceP
        /// \details update as: P=F+gamma*G, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double MixedStepTRS4() = 0;

        /////////////////////////////////////////////////
        /// \fn MwWeeneyUpdate()
        /// \brief updates P and returns new traceP
        /// \details update as: 3P^2 - 2P^3
        /////////////////////////////////////////////////
        virtual double McWeeneyUpdate(const double) = 0;

        // public virtual functions that can or must be overwritten
    public:
        /// @brief Transform Fock Matrix from AO to MO basis on host
        /// @param F : Fock Matrix object
        virtual void TransformAO2MO(Matrix<double> &F);

        /// @brief Transform Density from MO to AO basis on host
        /// @param Dens : Density Matrix object
        virtual void TransformMO2AO(Matrix<double> &Dens);

        /// @brief Load Density Matrix guess to member variable
        /// @param Dens : Density Matriox object
        virtual void SetDensity(Matrix<double> &Dens) = 0;

        /// @brief Get density from memeber variables
        /// @param Dens : Density Matriox object
        virtual void GetDensity(Matrix<double> &Dens) = 0;

        /// @brief Get an estimate of the Fermi level as well as the maximaal and minimal Fock Matrix entry
        /// @param Fock : Fock Matrix object
        /// @param cpot : Fermi Level
        /// @param hmax : Maximal Fock Matrix element
        /// @param hmin  : Minimal Fock Matrix element
        virtual void GetBoundsGershgorin(Matrix<double> &Fock, double &cpot, double &hmax, double &hmin);

        /// @brief Generate Density guess based on Gershgorins model
        /// @param EFermi : Fermi level
        /// @param Fmax : Maximal Fock Matrix element
        /// @param Fmin : Minimal Fock Matrix element
        /// @param elnum : number of electrons
        /// @param Fock : Fock Matrix Object
        /// @param Dens : Density Matrix object
        virtual void GetDensityGuess(const double EFermi, const double Fmax, const double Fmin, const double elnum, Matrix<double> &Fock, Matrix<double> &Dens);

        ///
        virtual void GetEnergyWeightedDensity(Matrix<double>& Fock, Matrix<double>& Dens, Matrix<double>& WDens);
    };

}
#endif