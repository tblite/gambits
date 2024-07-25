template<>
    void PolynomialFactoryPure<double, gpu_BLAS>::GetDensity(Matrix<double> &Dens) 
    {
        CopyVectors(*cudart_, P_, Dens);
        Dens.copy2host(*cudart_);
    };

    template<>
    void PolynomialFactoryPure<float, gpu_BLAS>::GetDensity(Matrix<double> &Dens) 
    {
        CopyVectors(*cudart_, P_, Dens);
        Dens.copy2host(*cudart_);
    };

    template<>
    void PolynomialFactoryPure<double, gpu_BLAS>::SetDensity(Matrix<double> &Dens) 
    {
        CopyVectors(*cudart_, Dens, P_);
    };

    template<>
    void PolynomialFactoryPure<float, gpu_BLAS>::SetDensity(Matrix<double> &Dens) 
    {
        CopyVectors(*cudart_, Dens, P_);
    };

    template <>
    void PolynomialFactoryPure<float, gpu_BLAS>::UpdateDiagonal(Matrix<float> &mat)
    {
        mat.copy2device(*cudart_);
        Purification_kernel::UpdateDiagonalGPU(ndim_, mat.gpu_data(), cudart_->gridSize(ndim_,1));
    }

    template <>
    void PolynomialFactoryPure<double, gpu_BLAS>::UpdateDiagonal(Matrix<double> &mat)
    {
        mat.copy2device(*cudart_);
        Purification_kernel::UpdateDiagonalGPU(ndim_, mat.gpu_data(), cudart_->gridSize(ndim_,1));
    }

    template class PolynomialFactoryPure<double, gpu_BLAS>;
    template class PolynomialFactoryPure<float, gpu_BLAS>;
