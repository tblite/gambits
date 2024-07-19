#pragma once
#include "tcgmblas_wrap.hpp"
namespace Purification
{   
    using namespace gpuBLAS;
    using namespace cpuBLAS;
    
    class PolynomialFactory
    {
        protected:
    
            Timer* timer_;
            size_t ndim_ = 0;
            

        public:
            
            PolynomialFactory(const size_t ndim, Timer* timer) {timer_ = timer; ndim_ = ndim;};
            virtual ~PolynomialFactory() {};
        public:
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
            virtual double McWeeneyUpdate() = 0;

            virtual void Reset() = 0;

            virtual void SetDensity(Matrix<double>& D) = 0;

            virtual void GetDensity(Matrix<double>& D) = 0;
    };

    template<typename T, typename blas_impl>
    class PolynomialFactoryPure : public PolynomialFactory
    {   
            

            typedef typename blas_impl::SIDE SIDE;
            typedef typename blas_impl::UPLO UPLO;
            typedef typename blas_impl::Run Run;
        protected:
            
            Matrix<T> P_;

            SIDE lcu_ = blas_impl::Left, rcu_ = blas_impl::Right;
            UPLO upcu_ = blas_impl::Up, locu_ = blas_impl::Lo;

            Run cudart_;

            double trace_P_ = 0;

        public:
            
            PolynomialFactoryPure(const size_t ndim, Timer* timer);
            virtual ~PolynomialFactoryPure() {};
        public:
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
            virtual double McWeeneyUpdate() = 0;

            void SetDensity(Matrix<double>& D) override;

            void GetDensity(Matrix<double>& D) override;

        protected:
            // retrieve matrix trace from GPU
            /////////////////////////////////////////////////
            /// \fn double ComputeTrace(const double* Matrix);
            /// \brief Wrapper to compute trace (CPU or GPU). In mixed precision,
            ///        this just the vector storing the diagonal is passed in
            /// \param[in] pointer to matrix (FP64) either on host or device
            /////////////////////////////////////////////////
            double ComputeTrace(const Matrix<T> &Matrix);

            /////////////////////////////////////////////////
            /// \fn void UpdateDiagonal(float* Matrix);
            /// \brief This routine makes sure that the diagonal
            ///        elements never fall out of the range [0,1]
            /// \param[inout] pointer to matrix (FP32) either on host or device
            /////////////////////////////////////////////////
            void UpdateDiagonal(Matrix<T> &mat);

            /////////////////////////////////////////////////
            /// \fn double GetTraceP();
            /// \brief Get trace of current P
            /////////////////////////////////////////////////
            double GetTraceP();
        
    };

    template <typename T, typename blas_impl>
    class PolynomialFactory2 : public PolynomialFactoryPure<T, blas_impl>
    {
        using BLAS = blas_impl;

    public:
        PolynomialFactory2(const size_t ndim, Timer* timer);
        virtual ~PolynomialFactory2(){};
        // bools to keep track of if Density multiply is up to date or not
        bool IsPP_ = false;
        // trace of various Matrices
        double tracePP_ = 0;

    protected:
        Matrix<T> P2_ ;

    protected:

        /////////////////////////////////////////////////
        /// \fn double GetPP();
        /// \brief compute P*P and return trace
        /////////////////////////////////////////////////
        double GetPP(); // compute P*P     (+trace)

    public:
        // update routines (return the trace)
        /////////////////////////////////////////////////
        /// \fn RaiseOccup2()
        /// \brief updates P (raising occupation) and returns new traceP
        /// \details update as: P=2P-P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double RaiseOccup2() override;

        /////////////////////////////////////////////////
        /// \fn LowerOccup2()
        /// \brief updates P (lowering occupation) and returns new traceP
        /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double LowerOccup2() override;
        
        virtual void Reset() override;

    };

    template <typename T, typename blas_impl>
    class PolynomialFactory3 : public PolynomialFactory2<T, blas_impl>
    {
        using BLAS = blas_impl;

    public:
        PolynomialFactory3(const size_t ndim, Timer* timer);
        virtual ~PolynomialFactory3(){};
        // bools to keep track of if Density multiply is up to date or not
        bool IsP3_ = false;
        // trace of various Matrices
        double traceP3_ = 0;

    protected:
        Matrix<T> P3_;

    protected:

        /////////////////////////////////////////////////
        /// \fn double GetPP();
        /// \brief compute P*P and return trace
        /////////////////////////////////////////////////
        double GetP3(); // compute P*P     (+trace)

    public:
        /////////////////////////////////////////////////
            /// \fn MwWeeneyUpdate()
            /// \brief updates P and returns new traceP
            /// \details update as: 3P^2 - 2P^3
            /////////////////////////////////////////////////
            virtual double McWeeneyUpdate() override;
        
        virtual void Reset() override;
    };

    template <typename T, typename blas_impl>
    class PolynomialFactory4 : public PolynomialFactory3<T, blas_impl>
    {
        using BLAS = blas_impl;

    public:
        PolynomialFactory4(const size_t ndim, Timer* timer);
        virtual ~PolynomialFactory4(){};
        // bools to keep track of if Density multiply is up to date or not
        bool IsP4_ = false, IsGamma_ = false;
        // trace of various Matrices
        double traceP4_ = 0, traceF_ = 0, traceG_ = 0, gamma_ = 0;

    protected:
        Matrix<T> P4_;

    protected:

        /////////////////////////////////////////////////
        /// \fn double GetPP();
        /// \brief compute P*P and return trace
        /////////////////////////////////////////////////
        double GetP4(); // compute P*P     (+trace)



    public:
        // update routines (return the trace)
            /////////////////////////////////////////////////
            /// \fn RaiseOccup2()
            /// \brief updates P (raising occupation) and returns new traceP
            /// \details update as: P=2P-P*P, performs no matrix multiply (uses stored matrices)
            /////////////////////////////////////////////////
            virtual double RaiseOccup2() override;

            /////////////////////////////////////////////////
            /// \fn LowerOccup2()
            /// \brief updates P (lowering occupation) and returns new traceP
            /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
            /////////////////////////////////////////////////
            virtual double LowerOccup2() override;

            /////////////////////////////////////////////////
            /// \fn MixedStepTRS4()
            /// \brief updates P (exactly setting occupation) and returns new traceP
            /// \details update as: P=F+gamma*G, performs no matrix multiply (uses stored matrices)
            /////////////////////////////////////////////////
            virtual double MixedStepTRS4() override;
        
    };


} // namespace Purification
