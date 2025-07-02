#ifdef _CUDA
/// @brief Transform Fock Matrix from AO to MO basis on host
/// @param F : Fock Matrix object
template <>
void AOMOTransformerIncremental<gpu_BLAS>::TransformAO2MO(Matrix<double> &Fock)
{
    if (fast_)
    {
        
         
    if (first_iter)
    {
        // copy into the intial one,
        timer_->push("First Transform");
        CopyVectors(*blas_rt_, Fock, F_ini);
        //F_ini = Fock;

        MatrixMatrixProduct(*blas_rt_, Fock, X_, tmp_);
        MatrixMatrixProduct(*blas_rt_, X_, tmp_, Fock, 1.0, 0.0, "T", "N"); 
        
        //F_ini_transform = Fock;
        CopyVectors(*blas_rt_, Fock, F_ini_transform); 
        CopyVectors(*blas_rt_, X_, X_FP32);
        if (blas_rt_->criticalMem())
        {
            X_.deallocateGPU(*blas_rt_);
            tmp_.deallocateGPU(*blas_rt_);
            F_ini.copy2host(*blas_rt_);
            F_ini_transform.copy2host(*blas_rt_);
            X_FP32.copy2host(*blas_rt_);
        }
        timer_->pop();
    }
    else
    {   
        timer_->push("AOMO Transform");
 
        // delta F stored in Fock
        AddVectors(*(blas_rt_), -1.0, F_ini, Fock);
        // copy to FP32
        //add increment to to th reference
        AddVectors(*(blas_rt_), 1.0, Fock, F_ini);
        
        CopyVectors(*(blas_rt_), Fock, Fock_FP32);
        MatrixMatrixProduct(*blas_rt_, Fock_FP32, X_FP32, tmp_FP32);
        MatrixMatrixProduct(*blas_rt_, X_FP32, tmp_FP32, Fock_FP32, 1.0, 0.0, "T", "N");
        CopyVectors(*(blas_rt_),Fock_FP32, Fock);
        AddVectors(*(blas_rt_), 1.0, F_ini_transform, Fock);

        CopyVectors(*(blas_rt_), Fock, F_ini_transform);
        
        Fock.copy2host(*blas_rt_);
        blas_rt_->synchronize();
        timer_->pop();
        if (blas_rt_->criticalMem())
        {
            F_ini.deallocateGPU(*blas_rt_);
            F_ini_transform.deallocateGPU(*blas_rt_);
            X_FP32.deallocateGPU(*blas_rt_);
            tmp_FP32.deallocateGPU(*blas_rt_);
        }
    }
    }
    else
    {
        if (first_iter)
    {
        // copy into the intial one,
        timer_->push("First Transform");
        F_ini = Fock;

        MatrixMatrixProduct(*blas_rt_, Fock, X_, tmp_);
        MatrixMatrixProduct(*blas_rt_, X_, tmp_, Fock, 1.0, 0.0, "T", "N");
        
        Fock.copy2host(*blas_rt_);
        X_.copy2host(*blas_rt_);
        if (blas_rt_->criticalMem())
        {
            tmp_.deallocateGPU(*blas_rt_);
        }
        blas_rt_->synchronize();
        CopyVectors(X_, X_FP32);
        F_ini_transform = Fock;
        
        timer_->pop();
    }
    else
    {   
        timer_->push("AOMO Transform");

        Fock.copy2host(*blas_rt_);
        blas_rt_->synchronize();
        cpu::AddVectors(-1.0, F_ini, Fock);
        // copy to FP32
        CopyVectors(Fock, Fock_FP32);
        
        MatrixMatrixProduct(*blas_rt_, Fock_FP32, X_FP32, tmp_FP32);
        MatrixMatrixProduct(*blas_rt_, X_FP32, tmp_FP32, Fock_FP32, 1.0, 0.0, "T", "N");
        Fock_FP32.copy2host(*blas_rt_);
        blas_rt_->synchronize();
        CopyVectors( Fock_FP32, Fock);
        cpu::AddVectors( 1.0, F_ini_transform, Fock);

        if (blas_rt_->criticalMem())
        {
            X_FP32.deallocateGPU(*blas_rt_);
            tmp_FP32.deallocateGPU(*blas_rt_);
        }
        
        timer_->pop();
    }
    }
    
};

template <>
void AOMOTransformerIncremental<gpu_BLAS>::Reset()
{
    first_iter = true;
    //new_scf = true;
    //
};

template <>
void AOMOTransformerIncremental<gpu_BLAS>::TransformMO2AO(Matrix<double> &Dens)
{
    if (fast_)
    {
    if (first_iter)
    {
        timer_->push("First Transform");
        // copy into the intial one,
        CopyVectors(*blas_rt_, Dens, D_ini);
 
        MatrixMatrixProduct(*blas_rt_, Dens, X_, tmp_, 1.0, 0.0, "N", "T");
        MatrixMatrixProduct(*blas_rt_, X_, tmp_, Dens, 1.0, 0.0);

        CopyVectors(*blas_rt_, Dens, D_ini_transform);

        first_iter = false;
        if (blas_rt_->criticalMem())
        {
            tmp_.deallocateGPU(*blas_rt_);
            X_.deallocateGPU(*blas_rt_);
        }
        
        timer_->pop();
    }
    else
    {
        timer_->push("MOAO Transform");
       
        AddVectors(*blas_rt_, -1.0, D_ini, Dens);
        // add current increment to the new reference state
        AddVectors(*(blas_rt_), 1.0, Dens, D_ini);

        CopyVectors(*blas_rt_, Dens, D_FP32);
        MatrixMatrixProduct(*blas_rt_, D_FP32, X_FP32, tmp_FP32, 1.0, 0.0, "N", "T");
        MatrixMatrixProduct(*blas_rt_, X_FP32, tmp_FP32, D_FP32, 1.0);
        
        CopyVectors(*blas_rt_, D_FP32, Dens);
        AddVectors(*blas_rt_, 1.0, D_ini_transform, Dens);

        CopyVectors(*(blas_rt_), Dens, D_ini_transform);

        if (blas_rt_->criticalMem())
        {
            D_ini.copy2host(*blas_rt_);
            D_ini_transform.copy2host(*blas_rt_);
            X_FP32.deallocateGPU(*blas_rt_);
            tmp_FP32.deallocateGPU(*blas_rt_);
        }
        Dens.copy2host(*blas_rt_);
        blas_rt_->synchronize();
        timer_->pop();
    }
    }
    else
    {
        if (first_iter)
    {
        timer_->push("First Transform");
        Dens.copy2host(*blas_rt_);
        blas_rt_->synchronize();
        // copy into the intial one,
        D_ini = Dens;

        MatrixMatrixProduct(*blas_rt_, Dens, X_, tmp_, 1.0, 0.0, "N", "T");
        MatrixMatrixProduct(*blas_rt_, X_, tmp_, Dens, 1.0, 0.0);

        Dens.copy2host(*blas_rt_);
        blas_rt_->synchronize();

        D_ini_transform = Dens;
        first_iter = false;
        if (blas_rt_->criticalMem())
        {
            tmp_.deallocateGPU(*blas_rt_);
            X_.deallocateGPU(*blas_rt_);
        }
        
        timer_->pop();
    }
    else
    {
        timer_->push("MOAO Transform");
        Dens.copy2host(*blas_rt_);
        blas_rt_->synchronize();
        // delta F stored in Fock
        cpu::AddVectors( -1.0, D_ini, Dens);
        // copy to FP32
        CopyVectors(Dens, D_FP32); 
    

        D_FP32.copy2device(*blas_rt_);
        MatrixMatrixProduct(*blas_rt_, D_FP32, X_FP32, tmp_FP32, 1.0, 0.0, "N", "T");
        MatrixMatrixProduct(*blas_rt_, X_FP32, tmp_FP32, D_FP32, 1.0);
        D_FP32.copy2host(*blas_rt_);
        blas_rt_->synchronize();
        if (blas_rt_->criticalMem())
        {
            X_FP32.deallocateGPU(*blas_rt_);
            tmp_FP32.deallocateGPU(*blas_rt_);
        }
        CopyVectors(D_FP32, Dens);
        cpu::AddVectors( 1.0, D_ini_transform, Dens);
        
        timer_->pop();
    }
    }
};

#endif // _CUDA