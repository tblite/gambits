#pragma once
#include "base.hpp"

namespace Purification
{
    template<typename blas_impl>
    class AOMOTransformerPure : public AOMOTransformer<blas_impl>
    {
        
        protected:
            using Run = typename AOMOTransformer<blas_impl>::Run;
            template<typename U>
            using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;;
            template<typename U>
            using LowTriMatrix = typename TensorFactory<blas_impl>::template LowTriMatrix<U>;
            template<typename U>
            using Vector = typename TensorFactory<blas_impl>::template Vector<U>;
            std::shared_ptr<Run> blas_rt_;
            using AOMOTransformer<blas_impl>::X_;
            template <typename high>
            using Matrix_ = typename TensorFactory<blas_impl>::template MixedPrecisionMatrix<high>;

            Matrix_<double> tmp_;

        public: 
            AOMOTransformerPure(const int ndim, std::shared_ptr<Run>& blas_rt, std::shared_ptr<Timer>& timer);
            ~AOMOTransformerPure();

            virtual void TransformAO2MO(Matrix_<double>&) override;
            virtual void TransformMO2AO(Matrix_<double>&) override;

            void SetTransformationMatrix(const double *) override;
            double* GetCoefficients() override {return X_.data();};

    };
} // namespace Purification
