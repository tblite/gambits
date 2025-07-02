#ifdef _CUDA

template<>
    void PolynomialFactoryPure<double, gpu_BLAS>::GetDensity(Matrix<double> &Dens) 
    {
        CopyVectors(*cudart_, P_, Dens);
        Dens.copy2host(*cudart_);
        cudart_->synchronize();
    };

    template<>
    void PolynomialFactoryPure<float, gpu_BLAS>::GetDensity(Matrix<double> &Dens) 
    {
        CopyVectors(*cudart_, P_, Dens);
        Dens.copy2host(*cudart_);
        cudart_->synchronize();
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
        Purification_kernel::UpdateDiagonalGPU(*cudart_, ndim_, mat.gpu_data());
    }

    template <>
    void PolynomialFactoryPure<double, gpu_BLAS>::UpdateDiagonal(Matrix<double> &mat)
    {
        mat.copy2device(*cudart_);
        Purification_kernel::UpdateDiagonalGPU(*cudart_, ndim_, mat.gpu_data());
    }

    // compute trace of density matrix
    // use GPU kernels to compute trace w/o pulling the entire matrix back to the CPU
    template <>
    double PolynomialFactoryPure<double, gpu_BLAS>::ComputeTrace_(const Matrix<double> &Matrix)
    {
        double trace = 0.0;
        timer_->push("trace"); 
        if (grid_v.size() == 0)
        {
            grid_v = Vector<double>(cudart_->gridSize(ndim_ ,1));
        }
        trace = ComputeTrace(*cudart_, Matrix, grid_v);
        timer_->pop();
        return trace;
    }

    // compute trace of density matrix
    // use GPU kernels to compute trace w/o pulling the entire matrix back to the CPU
    template <>
    double PolynomialFactoryPure<float, gpu_BLAS>::ComputeTrace_(const Matrix<float> &Matrix)
    {
        double trace = 0.0;
        timer_->push("trace"); 
        if (grid_v.size() == 0)
        {
            grid_v = Vector<float>(cudart_->gridSize(ndim_ ,1));
        };
        trace = ComputeTrace(*cudart_, Matrix, grid_v);
        timer_->pop();
        return trace;
    }

    template class PolynomialFactoryPure<double, gpu_BLAS>;
    template class PolynomialFactoryPure<float, gpu_BLAS>;

#endif // _CUDA