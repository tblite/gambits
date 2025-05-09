#pragma once
#include "../lahva_wrap.hpp"
#include "../../utils/context.hpp"

#include "../polynomial-factory/base.hpp"
#include "../density-guess/guesses.hpp"

//#include "../base.hpp"
namespace Purification
{
    
    class DensityPurifierBase;
    
    template<typename blas_impl>
    class DMPSchemeBase{
        protected:
            size_t iter_ = 0;
        public:
            DMPSchemeBase() {};
            virtual ~DMPSchemeBase();
            virtual int Purify(Context::Context* ctx, std::shared_ptr<PolynomialFactory<blas_impl>>& poly, const double elnum) = 0;

    };

    template<typename blas_impl>
    class SP2Niklasson : public DMPSchemeBase<blas_impl>
    {   
        public:
            SP2Niklasson(): DMPSchemeBase<blas_impl>() {};
            ~SP2Niklasson() {};
            int Purify(Context::Context* ctx, std::shared_ptr<PolynomialFactory<blas_impl>>& poly, const double elnum) override;
        
    };

    template<typename blas_impl>
    class SP2NiklassonAccelerated : public DMPSchemeBase<blas_impl>
    {   
        protected:
            std::shared_ptr<DMPDensityGuess<blas_impl>> guess_;
            double gap_;
            double gamma_ = 6- 4 * std::sqrt(2);
            std::vector<bool> p_;
            std::vector<double> accel_;
            std::vector<double> frob_;
            std::vector<double> traces_;
            std::shared_ptr<Timer> timer_;

            double lumo_in, lumo_out, homo_in, homo_out;

        public:
            SP2NiklassonAccelerated(std::shared_ptr<DMPDensityGuess<blas_impl>>& guess, std::shared_ptr<Timer>& timer) : 
                DMPSchemeBase<blas_impl>() {
                guess_ = guess; timer_ = timer;};
            virtual ~SP2NiklassonAccelerated() {};
            int Purify(Context::Context* ctx, std::shared_ptr<PolynomialFactory<blas_impl>>& poly, const double elnum) override;
        protected:
            void EigenvalueBounds(); 
    };

    template<typename blas_impl>
    class TRS4Niklasson : public DMPSchemeBase<blas_impl>
    {   
        using DMPSchemeBase<blas_impl>::iter_;
        public: 
            TRS4Niklasson() : DMPSchemeBase<blas_impl>() {};
            ~TRS4Niklasson() {};
            int Purify(Context::Context* ctx, std::shared_ptr<PolynomialFactory<blas_impl>>& poly, const double elnum) override;
    };

    template<typename blas_impl>
    class McWeeney : public DMPSchemeBase<blas_impl>
    {   
        public:
            McWeeney() : DMPSchemeBase<blas_impl>() {};
            ~McWeeney() {};
            int Purify(Context::Context* ctx, std::shared_ptr<PolynomialFactory<blas_impl>>& poly, const double elnum) override;
    };

} // namespace 

