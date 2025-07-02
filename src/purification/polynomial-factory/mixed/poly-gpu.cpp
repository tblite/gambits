#ifdef _CUDA

template<>
    void PolynomialFactoryMixed<gpu_BLAS>::GetDensity(Matrix<double> &Dens) 
    {
        Dens.copy2device(*(this->cudart_));
        Purification_kernel::GetMatrixMixed(*(this->cudart_), P_diag_, P_, Dens);
        Dens.copy2host(*(this->cudart_));
        this->cudart_->synchronize();
        if (this->cudart_->criticalMem())
        {
            P_.deallocateGPU(*(this->cudart_));
            P_diag_.deallocateGPU(*(this->cudart_));
        }
    };


    template<>
    void PolynomialFactoryMixed<gpu_BLAS>::SetDensity(Matrix<double> &Dens) 
    {
        Dens.copy2device(*(this->cudart_));
        P_diag_.copy2device(*(this->cudart_));
        P_.copy2device(*(this->cudart_));
        Purification_kernel::SetMatrixMixed(*(this->cudart_), Dens, P_diag_, P_);
        if (this->cudart_->criticalMem())
        {
            Dens.deallocateGPU(*(this->cudart_));
        }
    };

    

    template <>
    void PolynomialFactoryMixed<gpu_BLAS>::UpdateDiagonal(Vector<double>& vec ,Matrix<float> &mat)
    {
        mat.copy2device(*(this->cudart_));
        vec.copy2device(*(this->cudart_));
        Purification_kernel::UpdateDiagonalMixedGPU(*(this->cudart_), vec.size(), vec.gpu_data(), mat.gpu_data());
    }

    template <>
    double PolynomialFactoryMixed<gpu_BLAS>::ComputeTrace_(const Vector<double> &vec)
    {
        double trace = 0.0;
        timer_->push("trace");
        cudart_->setblockSize(128);
        if (grid_v.size() == 0)
        {
            grid_v = Vector<double>(cudart_->gridSize(ndim_ ,1));
        };
        trace = Sum(*cudart_, vec, grid_v);
        timer_->pop();
        cudart_->setblockSize(512);
        return trace;
    }

    template class PolynomialFactoryMixed<gpu_BLAS>;

#endif // _CUDA