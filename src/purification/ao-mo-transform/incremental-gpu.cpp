/// @brief Transform Fock Matrix from AO to MO basis on host
    /// @param F : Fock Matrix object
    template<>
    void AOMOTransformerIncremental<gpu_BLAS>::TransformAO2MO(Matrix<double>& Fock)
    {
        if (first_iter)
        {   
            tmp_ = Matrix<double>(X_.shape());

            //copy into the intial one,
            F_ini = Fock;
            
            MatrixMatrixProduct(*blas_rt_, Fock, X_, tmp_);
            MatrixMatrixProduct(*blas_rt_, X_, tmp_, Fock, 1.0, 0.0, "T", "N");
            
            Fock.copy2host(*blas_rt_);
            F_ini_transform = Fock;
            
            tmp_FP32 = Matrix<float>(Fock.shape());
            tmp_FP32.copy2device(*blas_rt_);
            X_FP32 = Matrix<float>(Fock.shape());
            X_FP32.copy2device(*blas_rt_);
            CopyVectors(*blas_rt_, X_, X_FP32);
            
        }
        else
        {
            Matrix<float> Fock_FP32(Fock.shape());
            // delta F stored in Fock
            cpuBLAS::AddVectors(-1.0, F_ini, Fock);
            // copy to FP32
            
            cpuBLAS::CopyVectors(Fock, Fock_FP32);

            Fock_FP32.copy2device(*blas_rt_);
            MatrixMatrixProduct(*blas_rt_, Fock_FP32, X_FP32, tmp_FP32);
            MatrixMatrixProduct(*blas_rt_, X_FP32, tmp_FP32, Fock_FP32, 1.0, 0.0, "T", "N");
            Fock_FP32.copy2host(*blas_rt_);

            cpuBLAS::CopyVectors(Fock_FP32, Fock);
            cpuBLAS::AddVectors(1.0, F_ini_transform, Fock); 

        }

    };

    template<>
    void AOMOTransformerIncremental<gpu_BLAS>::TransformMO2AO(Matrix<double>& Dens)
    {
        
       if (first_iter)
        {
            //copy into the intial one,
            D_ini = Dens;
        
            Dens.copy2device(*blas_rt_);
            MatrixMatrixProduct(*blas_rt_, Dens, X_, tmp_, 1.0, 0.0, "N", "T");
            MatrixMatrixProduct(*blas_rt_, X_, tmp_, Dens, 2.0, 0.0);
            
            Dens.copy2host(*blas_rt_);

            D_ini_transform = Dens;
            first_iter = false;
        }
        else
        {
            Matrix<float> D_FP32(Dens.shape());
            // delta F stored in Fock
            cpuBLAS::AddVectors(-1.0, D_ini, Dens);
            // copy to FP32
            
            cpuBLAS::CopyVectors(Dens, D_FP32);

            D_FP32.copy2device(*blas_rt_);
            MatrixMatrixProduct(*blas_rt_, D_FP32, X_FP32, tmp_FP32, 1.0, 0.0, "N", "T");
            MatrixMatrixProduct(*blas_rt_, X_FP32, tmp_FP32, D_FP32, 2.0);
            D_FP32.copy2host(*blas_rt_);

            cpuBLAS::CopyVectors(D_FP32, Dens);
            cpuBLAS::AddVectors(1.0, D_ini_transform, Dens); 

        }
        
    };