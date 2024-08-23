template<>
    void PolynomialFactoryMixed<gpu_BLAS>::GetDensity(Matrix<double> &Dens) 
    {
        Purification_kernel::GetMatrixMixed(*(this->cudart_), P_diag_, P_, Dens);
        Dens.copy2host(*(this->cudart_));
        this->cudart_->synchronize();
    };


    template<>
    void PolynomialFactoryMixed<gpu_BLAS>::SetDensity(Matrix<double> &Dens) 
    {
        Dens.copy2device(*(this->cudart_));
        P_diag_.copy2device(*(this->cudart_));
        P_.copy2device(*(this->cudart_));
        Purification_kernel::SetMatrixMixed(*(this->cudart_), Dens, P_diag_, P_);
    };

    

    template <>
    void PolynomialFactoryMixed<gpu_BLAS>::UpdateDiagonal(Vector<double>& vec ,Matrix<float> &mat)
    {
        mat.copy2device(*(this->cudart_));
        vec.copy2device(*(this->cudart_));
        Purification_kernel::UpdateDiagonalMixedGPU(vec.size(), vec.gpu_data(), mat.gpu_data(), this->cudart_->gridSize(ndim_,2));
    }

    template class PolynomialFactoryMixed<gpu_BLAS>;
