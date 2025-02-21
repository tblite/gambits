#include "base.hpp"

namespace Purification
{

    using namespace cpuBLAS;
    

    template <>
    void DensityPurifier<cpu_BLAS>::GetGrad(const double *F, const double *D, double *WD)
    {
        X_ = Matrix<double>(F_.shape(), this->trafo_->GetCoefficients(), false);
        cpuBLAS::CopyVectors(F_.size(), F, F_.data());

        cpuBLAS::CopyVectors(D_.size(), D, D_.data());
        Matrix<double> WDens(F_.shape(), WD, false);
        if (tmp_grad_.size() == 0)
            tmp_grad_ = Matrix<double>(D_.shape());

        MatrixMatrixProduct(*(blas_rt_), F_, D_, tmp_grad_);
        MatrixMatrixProduct(*(blas_rt_), X_, X_, D_, 1.0, 0.0, "N", "T");
        MatrixMatrixProduct(*(blas_rt_), D_, tmp_grad_, WDens);
    }
#ifdef _CUDA
    using namespace gpuBLAS;
    template <>
    void DensityPurifier<gpu_BLAS>::GetGrad(const double *F, const double *D, double *WD)
    {
        X_ = Matrix<double>(F_.shape(), this->trafo_->GetCoefficients(), false);
        cpuBLAS::CopyVectors(F_.size(), F, F_.data());
        cpuBLAS::CopyVectors(D_.size(), D, D_.data());

        Matrix<double> WDens(F_.shape(), WD, false);

        if (tmp_grad_.size() == 0)
            tmp_grad_ = Matrix<double>(D_.shape());

        if (this->n_ > 30)
        {
            WDens.copy2device(*blas_rt_);
            F_.updateGPUvalues(*blas_rt_);
            D_.updateGPUvalues(*blas_rt_);
            MatrixMatrixProduct(*(blas_rt_), F_, D_, tmp_grad_);
            MatrixMatrixProduct(*(blas_rt_), X_, X_, D_, 1.0, 0.0, "N", "T");
            MatrixMatrixProduct(*(blas_rt_), D_, tmp_grad_, WDens);
            WDens.copy2host(*(blas_rt_));
            blas_rt_->synchronize();
            F_.deallocateGPU(*blas_rt_);
            D_.deallocateGPU(*blas_rt_);
        }
        else
        {
            // std::cout << "Small Matrix" << std::endl;
            MatrixMatrixProduct(F_, D_, tmp_grad_);
            MatrixMatrixProduct(X_, X_, D_, 1.0, 0.0, "N", "T");
            MatrixMatrixProduct(D_, tmp_grad_, WDens);
        }
    }

    template void DensityPurifier<gpuBLAS::gpu_BLAS>::GetGrad(const double *F, const double *D, double *WD);
#endif
    template void DensityPurifier<cpuBLAS::cpu_BLAS>::GetGrad(const double *F, const double *D, double *WD);

} // namespace Purification
