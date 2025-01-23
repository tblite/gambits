#pragma once
#include "../base.hpp"
namespace Purification
{

    template <typename T, typename blas_impl>
    class PolynomialFactoryPure : public PolynomialFactory<blas_impl>
    {
    public:
        using Run = typename TensorFactory<blas_impl>::RunTime;
        template <typename U>
        using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;
        template <typename U>
        using Vector = typename TensorFactory<blas_impl>::template Vector<U>;

    protected:
        using PolynomialFactory<blas_impl>::timer_;
        Matrix<T> P_;

        std::shared_ptr<Run> cudart_;
        Vector<T> grid_v;
        Vector<T> grid_m;
        double traceP_ = 0;

    public:
        PolynomialFactoryPure(const size_t ndim, std::shared_ptr<Run> &blas_rt, std::shared_ptr<Timer> &timer);
        virtual ~PolynomialFactoryPure();

    public:
        // update routines (return the trace)
        /////////////////////////////////////////////////
        /// \fn RaiseOccup2()
        /// \brief updates P (raising occupation) and returns new traceP
        /// \details update as: P=2P-P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double RaiseOccup2(double) = 0;

        /////////////////////////////////////////////////
        /// \fn LowerOccup2()
        /// \brief updates P (lowering occupation) and returns new traceP
        /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double LowerOccup2(double) = 0;

        void SetDensity(Matrix<double> &D) override;

        void GetDensity(Matrix<double> &D) override;

        /////////////////////////////////////////////////
        /// \fn double GetTraceP();
        /// \brief Get trace of current P
        /////////////////////////////////////////////////
        double GetTraceP();

    protected:
        // retrieve matrix trace from GPU
        /////////////////////////////////////////////////
        /// \fn double ComputeTrace(const double* Matrix);
        /// \brief Wrapper to compute trace (CPU or GPU). In mixed precision,
        ///        this just the vector storing the diagonal is passed in
        /// \param[in] pointer to matrix (FP64) either on host or device
        /////////////////////////////////////////////////
        double ComputeTrace_(const Matrix<T> &Matrix);

        /////////////////////////////////////////////////
        /// \fn void UpdateDiagonal(float* Matrix);
        /// \brief This routine makes sure that the diagonal
        ///        elements never fall out of the range [0,1]
        /// \param[inout] pointer to matrix (FP32) either on host or device
        /////////////////////////////////////////////////
        void UpdateDiagonal(Matrix<T> &mat);
    };

    template <typename T, typename blas_impl>
    class PolynomialFactory2 : public PolynomialFactoryPure<T, blas_impl>
    {

        using Run = typename TensorFactory<blas_impl>::RunTime;
        template <typename U>
        using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;
        template <typename U>
        using Vector = typename TensorFactory<blas_impl>::template Vector<U>;

       

    public:
        PolynomialFactory2(const size_t ndim, std::shared_ptr<Run> &blas_rt, std::shared_ptr<Timer> &timer);
        virtual ~PolynomialFactory2();
        // bools to keep track of if Density multiply is up to date or not

    protected: 
        using PolynomialFactoryPure<T, blas_impl>::ComputeTrace_;
        Matrix<T> P2_;
        Matrix<T> tmp_;
        Vector<T> unit_;
        Vector<T> diag_;
        bool IsPP_ = false;
        // trace of various Matrices
        double tracePP_ = 0;

    public:
        /////////////////////////////////////////////////
        /// \fn double GetPP();
        /// \brief compute P*P and return trace
        /////////////////////////////////////////////////
        double GetPP(); // compute P*P     (+trace)

        // update routines (return the trace)
        /////////////////////////////////////////////////
        /// \fn RaiseOccup2()
        /// \brief updates P (raising occupation) and returns new traceP
        /// \details update as: P=2P-P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double RaiseOccup2(double alpha = 1) override;

        /////////////////////////////////////////////////
        /// \fn LowerOccup2()
        /// \brief updates P (lowering occupation) and returns new traceP
        /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double LowerOccup2(double alpha = 1) override;

        virtual void Reset() override;

        virtual double FrobeniusP_PP() override;

        virtual double TraceP_PP() override;

        double Frobenius_(const Matrix<T> &P_PP);
    };

    template <typename T, typename blas_impl>
    class PolynomialFactory3 : public PolynomialFactory2<T, blas_impl>
    {
        using BLAS = blas_impl;
        using Run = typename TensorFactory<blas_impl>::RunTime;
        template <typename U>
        using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;
        template <typename U>
        using Vector = typename TensorFactory<blas_impl>::template Vector<U>;

        
    public:
        PolynomialFactory3(const size_t ndim, std::shared_ptr<Run> &blas_rt, std::shared_ptr<Timer> &timer);
        virtual ~PolynomialFactory3() {};
        // bools to keep track of if Density multiply is up to date or not
        bool IsP3_ = false;
        // trace of various Matrices
        double traceP3_ = 0;

    protected:
        using PolynomialFactoryPure<T, blas_impl>::ComputeTrace_;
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
        virtual double McWeeneyUpdate(const double) override;

        virtual void Reset() override;
    };

    template <typename T, typename blas_impl>
    class PolynomialFactory4 : public PolynomialFactory3<T, blas_impl>
    {
        using BLAS = blas_impl;
        using Run = typename TensorFactory<blas_impl>::RunTime;
        template <typename U>
        using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;
        template <typename U>
        using Vector = typename TensorFactory<blas_impl>::template Vector<U>;

       
    public:
        PolynomialFactory4(const size_t ndim, std::shared_ptr<Run> &blas_rt, std::shared_ptr<Timer> &timer);
        virtual ~PolynomialFactory4() {};
        // bools to keep track of if Density multiply is up to date or not
        bool IsP4_ = false, IsGamma_ = false;
        // trace of various Matrices
        double traceP4_ = 0, traceF_ = 0, traceG_ = 0, gamma_ = 0;

    protected:
        using PolynomialFactoryPure<T, blas_impl>::ComputeTrace_;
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
        virtual double RaiseOccup2(double alpha = 1) override;

        /////////////////////////////////////////////////
        /// \fn LowerOccup2()
        /// \brief updates P (lowering occupation) and returns new traceP
        /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double LowerOccup2(double alpha = 1) override;

        /////////////////////////////////////////////////
        /// \fn MixedStepTRS4()
        /// \brief updates P (exactly setting occupation) and returns new traceP
        /// \details update as: P=F+gamma*G, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double MixedStepTRS4(const double) override;

        virtual double GetGamma(const double) override;

        virtual void Reset() override;
    };

} // namespace Purification
