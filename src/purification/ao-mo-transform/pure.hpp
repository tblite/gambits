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
            
            Matrix<double> X_ = Matrix<double>(Shape(this->ndim_, this->ndim_));
            Matrix<double> tmp_;
            LowTriMatrix<double> lowtri_ = LowTriMatrix<double>(3, 1.0);
            //Vector<double> vec = Vector<double>(3,0.0);
            //std::vector<Vector<double>> v = std::vector<Vector<double>>(3, Vector<double>(3));

        public: 
            AOMOTransformerPure(const int ndim, std::shared_ptr<Run>& blas_rt, std::shared_ptr<Timer>& timer);
            ~AOMOTransformerPure();

            virtual void TransformAO2MO(Matrix<double>&) override;
            virtual void TransformMO2AO(Matrix<double>&) override;

            void SetTransformationMatrix(const double *) override;
            double* GetCoefficients() override {return X_.data();};

    };
} // namespace Purification
