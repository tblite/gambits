#pragma once
#include "../tcgmblas_wrap.hpp"
#include "../context/context.hpp"
#include "../polynomial-factory/base.hpp"
#include "../density-guess/guesses.hpp"

//#include "../base.hpp"
namespace Purification
{
    class DensityPurifierBase;
    

    class DMPSchemeBase{
        protected:
            size_t iter_ = 0;
        public:
            DMPSchemeBase() = default;
            virtual ~DMPSchemeBase() ;
            virtual int Purify(Context* ctx, std::shared_ptr<PolynomialFactory>& poly, const double elnum) = 0;
            size_t getIter() {return iter_;};
    };

    class SP2Niklasson : public DMPSchemeBase
    {   
        public:
            SP2Niklasson(): DMPSchemeBase() {};
            ~SP2Niklasson() {};
            int Purify(Context* ctx, std::shared_ptr<PolynomialFactory>& poly, const double elnum) override;
        
    };

    class SP2NiklassonAccelerated : public DMPSchemeBase
    {   
        protected:
            std::shared_ptr<DMPDensityGuess> guess_;
            double gap_;
            double gamma_ = 6- 4 * std::sqrt(2);
            std::vector<bool> p_;
            std::vector<double> accel_;
            std::vector<double> frob_;
            std::vector<double> traces_;
            std::shared_ptr<Timer> timer_;
            
            

            double lumo_in, lumo_out, homo_in, homo_out;

        public:
            SP2NiklassonAccelerated(std::shared_ptr<DMPDensityGuess>& guess, std::shared_ptr<Timer>& timer) : DMPSchemeBase() {
                guess_ = guess; timer_ = timer;};
            ~SP2NiklassonAccelerated() {};
            int Purify(Context* ctx, std::shared_ptr<PolynomialFactory>& poly, const double elnum) override;
        protected:
            void EigenvalueBounds(); 
    };

    class TRS4Niklasson : public DMPSchemeBase
    {   
        public: 
            TRS4Niklasson() : DMPSchemeBase() {};
            ~TRS4Niklasson() {};
            int Purify(Context* ctx, std::shared_ptr<PolynomialFactory>& poly, const double elnum) override;
    };

    class McWeeney : public DMPSchemeBase
    {   
        public:
            McWeeney() : DMPSchemeBase() {};
            ~McWeeney() {};
            int Purify(Context* ctx, std::shared_ptr<PolynomialFactory>& poly, const double elnum) override;
    };

} // namespace 

