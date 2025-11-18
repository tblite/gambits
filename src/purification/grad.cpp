#include "base.hpp"

namespace Purification
{

    using namespace cpuBLAS;
    

    template <>
    void DensityPurifier<cpu_BLAS>::GetGrad(const double *F, const double *D, double *WD)
    {
        this->timer_->push("Gradient");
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
        this->timer_->push("Gradient");
        cpuBLAS::CopyVectors(F_.size(), F, F_.data());
        cpuBLAS::CopyVectors(D_.size(), D, D_.data());
        
        WDens_ = Matrix_<double>(F_.shape(), WD, false);

        if (tmp_grad_.size() == 0 && this->n_ > 250)
            tmp_grad_ = Matrix_<double>(D_.shape(), *blas_rt_);
        else if (tmp_grad_.size() == 0)
            tmp_grad_ = Matrix_<double>(D_.shape());
            

        if (this->n_ > 250)
        {
            WDens_.updateGPUvalues(*blas_rt_);
            F_.updateGPUvalues(*blas_rt_);
            D_.updateGPUvalues(*blas_rt_);
            
            blas_rt_->check_mem(F_.size() * sizeof(double)*2+ F_.size() * sizeof(float) * 10);
            if (blas_rt_->device_id() == -1 or !mp_rt_)
            {
                blas_rt_->check_mem(F_.size() * sizeof(double)*2);
                MatrixMatrixProduct(*(blas_rt_), F_, D_, tmp_grad_, 1.0, 0.0);
                MatrixMatrixProduct(*(blas_rt_), this->trafo_->X_, this->trafo_->X_, D_, 1.0, 0.0, "N", "T");
                MatrixMatrixProduct(*(blas_rt_), D_, tmp_grad_, WDens_, 1.0, 0.0);
            }
            else
            {
                mp_rt_->fast_mode = true;
                
                F_.resetSplit();
                D_.resetSplit();

                MatrixMatrixProduct(*(blas_rt_), *(mp_rt_), F_, D_, tmp_grad_, 1.0, 0.0);
                
                tmp_grad_.template deallocateSplitMatrices<float>(*blas_rt_);
                F_.template deallocateSplitMatrices<__half>(*blas_rt_);
                
                MatrixMatrixProduct(*(blas_rt_), *(mp_rt_), this->trafo_->X_, this->trafo_->X_, D_, 1.0, 0.0, "N", "T");
                
                D_.resetSplit();
                D_.template deallocateSplitMatrices<float>(*blas_rt_);
                this->trafo_->X_.template deallocateSplitMatrices<__half>(*blas_rt_);
                
                MatrixMatrixProduct(*(blas_rt_), *(mp_rt_), D_, tmp_grad_, WDens_, 1.0, 0.0);  
                
                D_.template deallocateSplitMatrices<__half>(*blas_rt_);
                tmp_grad_.template deallocateSplitMatrices<__half>(*blas_rt_);
                WDens_.template deallocateSplitMatrices<float>(*blas_rt_);
            }
            
            WDens_.copy2host(*(blas_rt_));
            if (this->blas_rt_->criticalMem())
            {
                WDens_.deallocateGPU(*blas_rt_);
                tmp_grad_.deallocateGPU(*blas_rt_);
                this->trafo_->X_.deallocateGPU(*blas_rt_);
                D_.deallocateGPU(*blas_rt_);
                F_.deallocateGPU(*blas_rt_);
            }
            
            blas_rt_->synchronize();
        }
        else
        {
            MatrixMatrixProduct(F_, D_, tmp_grad_);
            MatrixMatrixProduct(this->trafo_->X_, this->trafo_->X_, D_, 1.0, 0.0, "N", "T");
            MatrixMatrixProduct(D_, tmp_grad_, WDens_);
        }
        this->timer_->pop();
    }

#endif

} // namespace Purification
