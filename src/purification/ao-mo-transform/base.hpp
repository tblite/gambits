#pragma once
#include "../lahva_wrap.hpp"
namespace Purification
{
    template<typename blas_impl>
    class AOMOTransformer
    {
        protected:
            int ndim_;
                       
            std::shared_ptr<Timer> timer_;

        public:
            bool fast_ = true; 
            using Run = typename TensorFactory<blas_impl>::RunTime;
            template<typename U>
            using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;;
            AOMOTransformer(const int ndim, std::shared_ptr<Run>& blas_rt, std::shared_ptr<Timer>& timer);
            virtual ~AOMOTransformer();
            virtual void TransformAO2MO(Matrix<double>&) = 0;
            virtual void TransformMO2AO(Matrix<double>&) = 0;
            virtual void SetTransformationMatrix(const double *) = 0;
            virtual double* GetCoefficients() = 0;
            virtual void Reset() {};
        
    };
} // namespace Purification
