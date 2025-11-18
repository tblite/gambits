#pragma once 
#include "pure.hpp"

namespace Purification
{
    template<typename blas_impl>
    class AOMOTransformerIncremental : public AOMOTransformerPure<blas_impl>
    {
        protected:
            bool first_iter = true;
            using Run = typename AOMOTransformerPure<blas_impl>::Run;
            template<typename U>
            using Matrix = typename AOMOTransformerPure<blas_impl>::template Matrix<U>;
            using AOMOTransformerPure<blas_impl>::blas_rt_;
            template<typename U>
            using Matrix_ = typename AOMOTransformerPure<blas_impl>::template Matrix_<U>;
            bool host_ptr_ = false; // indicates if the transformation matrix is on host or device
            Matrix<double> F_ini, F_ini_transform, D_ini, D_ini_transform;
            
            Matrix<float> Fock_FP32, D_FP32;
            Matrix<float> tmp_FP32, X_FP32;
            
            using AOMOTransformer<blas_impl>::fast_;
            using AOMOTransformer<blas_impl>::X_;
#ifdef _CUDA
            std::shared_ptr<BLASwrap::gpuBLAS::MPRuntime> mp_rt_;
#endif
        public: 
#ifdef _CUDA
            AOMOTransformerIncremental(const int ndim, std::shared_ptr<Run>& blas_rt, std::shared_ptr<Timer>& timer, bool fast, const std::shared_ptr<gpuBLAS::MPRuntime> &mp_rt);
#endif
            AOMOTransformerIncremental(const int ndim, std::shared_ptr<Run>& blas_rt, std::shared_ptr<Timer>& timer, bool fast);
            ~AOMOTransformerIncremental();
            virtual void Reset() override;

            virtual void TransformAO2MO(Matrix_<double>&) override;
            virtual void TransformMO2AO(Matrix_<double>&) override;
    };
} // namespace Purification
