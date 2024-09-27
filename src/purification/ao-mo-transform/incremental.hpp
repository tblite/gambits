#pragma once 
#include "base.hpp"

namespace Purification
{
    template<typename blas_impl>
    class AOMOTransformerIncremental : public AOMOTransformer
    {
        using Run = typename std::conditional<std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value, CPURuntime, CudaRuntime>::type;
        protected:
            bool first_iter = true;
            std::shared_ptr<Run> blas_rt_;
            Matrix<double> F_ini, F_ini_transform, D_ini, D_ini_transform;
            Matrix<float> Fock_FP32, D_FP32;
            Matrix<float> tmp_FP32, X_FP32;
        public: 
            AOMOTransformerIncremental(const int ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer);
            ~AOMOTransformerIncremental();
            virtual void Reset() override;

            virtual void TransformAO2MO(Matrix<double>&) override;
            virtual void TransformMO2AO(Matrix<double>&) override;
    };
} // namespace Purification
