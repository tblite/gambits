#pragma once
#include "base.hpp"

namespace Purification
{
    template<typename blas_impl>
    class AOMOTransformerPure : public AOMOTransformer
    {
        using Run = typename std::conditional<std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value, CPURuntime, CudaRuntime>::type;
        protected:
            std::shared_ptr<Run> blas_rt_;
        
        public: 
            AOMOTransformerPure(const int ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer);
            ~AOMOTransformerPure();

            virtual void TransformAO2MO(Matrix<double>&) override;
            virtual void TransformMO2AO(Matrix<double>&) override;

    };
} // namespace Purification
