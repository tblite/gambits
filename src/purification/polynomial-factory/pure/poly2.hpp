#pragma once
#include "poly.hpp"

namespace Purification
{
    template <typename T, typename blas_impl>
    class PolynomialFactory2 : public PolynomialFactoryPure<T, blas_impl>
    {

    public:
        PolynomialFactory2(const size_t ndim, std::shared_ptr<BLASRuntime> &blas_rt, std::shared_ptr<Timer> &timer);
        virtual ~PolynomialFactory2();
        // bools to keep track of if Density multiply is up to date or not
        

    protected:
        Matrix<T> P2_;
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
        virtual double RaiseOccup2() override;

        /////////////////////////////////////////////////
        /// \fn LowerOccup2()
        /// \brief updates P (lowering occupation) and returns new traceP
        /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double LowerOccup2() override;

        virtual void Reset() override;
    };
} // namespace Purification
