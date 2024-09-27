#pragma once
#include "../tcgmblas_wrap.hpp"
namespace Purification
{
    class AOMOTransformer
    {
        protected:
            int ndim_;
            Matrix<double> X_;
            Matrix<double> tmp_;
            std::shared_ptr<Timer> timer_;

        public:
            AOMOTransformer(const int ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer);
            virtual ~AOMOTransformer();
            virtual void TransformAO2MO(Matrix<double>&) = 0;
            virtual void TransformMO2AO(Matrix<double>&) = 0;
            void SetTranformationMatrix(const double *);
            Matrix<double> GetCoefficients() {return X_;};
            virtual void Reset() {};
        
    };
} // namespace Purification
