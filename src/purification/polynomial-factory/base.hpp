#pragma once
#include "../lahva_wrap.hpp"
namespace Purification
{
    template<typename blas_impl>
    class PolynomialFactory 
    {
    public:
        using Run = typename TensorFactory<blas_impl>::RunTime;
        template<typename U>
        using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;
        template<typename U>
        using Vector = typename TensorFactory<blas_impl>::template Vector<U>;
        
    protected:
        std::shared_ptr<Timer> timer_;
        size_t ndim_ = 0;

    public:
        std::shared_ptr<Run> cudart_;
#ifdef _CUDA
        std::shared_ptr<BLASwrap::gpuBLAS::MPRuntime> mp_rt_;
#endif
        PolynomialFactory(const size_t ndim, std::shared_ptr<Run> &blas_rt, std::shared_ptr<Timer> &timer);
        virtual ~PolynomialFactory();
        
    public:
        // update routines (return the trace)
        /////////////////////////////////////////////////
        /// \fn RaiseOccup2()
        /// \brief updates P (raising occupation) and returns new traceP
        /// \details update as: P=2P-P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double RaiseOccup2(double alpha = 1) = 0;

        /////////////////////////////////////////////////
        /// \fn LowerOccup2()
        /// \brief updates P (lowering occupation) and returns new traceP
        /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double LowerOccup2(double alpha = 1) = 0;

        /////////////////////////////////////////////////
        /// \fn MixedStepTRS4()
        /// \brief updates P (exactly setting occupation) and returns new traceP
        /// \details update as: P=F+gamma*G, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double MixedStepTRS4(const double) { return 0; };

        /////////////////////////////////////////////////
        /// \fn MwWeeneyUpdate()
        /// \brief updates P and returns new traceP
        /// \details update as: 3P^2 - 2P^3
        /////////////////////////////////////////////////
        virtual double McWeeneyUpdate(const double) { return 0; };

        virtual double GetGamma(const double) {return 0;};

        virtual void Reset() = 0;

        virtual void SetDensity(Matrix<double> &D) = 0;

        virtual void GetDensity(Matrix<double> &D) = 0;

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

        virtual double FrobeniusP_PP() {return 0.0;};

        virtual double TraceP_PP() {return 0.0;};
    };
}