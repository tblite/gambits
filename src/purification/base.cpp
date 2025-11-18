#include "base.hpp"
#include "../utils/context.hpp"
#include "dmp-schemes/schemes.hpp"
#include "polynomial-factory/pure/poly.hpp"
#ifdef _CUDA
#include "polynomial-factory/mixed/poly.hpp"
#endif
#include "ao-mo-transform/pure.hpp"
#include "ao-mo-transform/incremental.hpp"
namespace Purification
{

    /// @brief Constructor for base class
    /// @param ndim : dimension = nmo
    /// @param nP : maximal exponent of Density Matrix needed
    template <>
    DensityPurifier<cpuBLAS::cpu_BLAS>::DensityPurifier(const size_t ndim, const PurificationMethod Type, const PurificationPrecision Precision)
        : n_{ndim}, n2_{ndim * ndim}, F_(Shape(ndim, ndim)), D_(Shape(ndim, ndim))
    {

        timer_ = std::make_shared<CPUTimer>();
        blas_rt_ = std::make_shared<Run>();
        trafo_ = std::make_unique<AOMOTransformerPure<cpuBLAS::cpu_BLAS>>(ndim, blas_rt_, timer_);
        guess_ = std::make_shared<Gershgorin>(ndim, blas_rt_);
        switch (Precision)
        {
        case PURIFICATION_PRECISION_FP32:
            this->SetScheme<float>(Type);
            break;
        case PURIFICATION_PRECISION_FP64:
            this->SetScheme<double>(Type);
            break;
        case PURIFICATION_PRECISION_MIXED:
            this->SetScheme<double>(Type);
            break;
        }
        timer_->pop();
    };
#ifdef _CUDA
    /// @brief Constructor for base class
    /// @param ndim : dimension = nmo
    /// @param nP : maximal exponent of Density Matrix needed
    template <>
    DensityPurifier<gpuBLAS::gpu_BLAS>::DensityPurifier(const size_t ndim, const PurificationMethod Type, const PurificationPrecision Precision)
        : n_{ndim}, n2_{ndim * ndim}, F_(Shape(ndim, ndim)), D_(Shape(ndim, ndim))
    {
        timer_ = std::make_shared<CPUTimer>();
        timer_->push("Setup");
        blas_rt_ = std::make_shared<CudaRuntime>(ndim, 10, true);
        blas_rt_->setCriticalMemoryRatio(0.30);
        timer_->pop();
        timer_->push("Create Purification");
        // blas_rt_->createStream();
        bool fast_ao_mo = true;
        if (blas_rt_->device_id() == -1)
        {
            fast_ao_mo = false;
            blas_rt_->check_mem(ndim * ndim * 6 * sizeof(double), false);
            if (blas_rt_->device_id() == -1)
                throw std::runtime_error("Not enough GPU memory.");
        }
        guess_ = std::make_shared<GershgorinGPU>(ndim, blas_rt_);
        timer_->pop();
        timer_->push("Create AO-MO Transformer");
        switch (Precision)
        {
        case PURIFICATION_PRECISION_FP32:
            trafo_ = std::make_unique<AOMOTransformerPure<gpuBLAS::gpu_BLAS>>(ndim, blas_rt_, timer_);
            this->SetScheme<float>(Type);
            break;
        case PURIFICATION_PRECISION_FP64:
            trafo_ = std::make_unique<AOMOTransformerPure<gpuBLAS::gpu_BLAS>>(ndim, blas_rt_, timer_);
            this->SetScheme<double>(Type);
            break;
        case PURIFICATION_PRECISION_MIXED:
            trafo_ = std::make_unique<AOMOTransformerIncremental<gpuBLAS::gpu_BLAS>>(ndim, blas_rt_, timer_, fast_ao_mo, this->mp_rt_);
            this->SetSchemeMixed(Type);
            break;
        case PURIFICATION_PRECISION_MIXED_FP16:
            this->mp_rt_ = std::make_shared<gpuBLAS::MPRuntime>();
            trafo_ = std::make_unique<AOMOTransformerIncremental<gpuBLAS::gpu_BLAS>>(ndim, blas_rt_, timer_, fast_ao_mo, this->mp_rt_);
            this->SetSchemeMixed(Type);
            this->poly_->mp_rt_ = this->mp_rt_;
            break;
        }
        timer_->pop();
    };
#endif

    template <typename blas_impl>
    template <typename T>
    void DensityPurifier<blas_impl>::SetScheme(const PurificationMethod PurificationType)
    {
        switch (PurificationType)
        {
        case PURIFICATION_TYPE_SP2:
            poly_ = std::make_shared<PolynomialFactory2<T, blas_impl>>(n_, blas_rt_, timer_);
            // uess_.reset(new OrbitalEnergyGuess(blas_rt_));
            dmp_ = std::make_unique<SP2Niklasson<blas_impl>>();
            break;
        case PURIFICATION_TYPE_SP2_ACC:
            poly_ = std::make_shared<PolynomialFactory2<T, blas_impl>>(n_, blas_rt_, timer_);
            // uess_.reset(new OrbitalEnergyGuess(blas_rt_));
            dmp_ = std::make_unique<SP2NiklassonAccelerated<blas_impl>>(guess_, timer_);
            break;
        case PURIFICATION_TYPE_TRS4:
            poly_ = std::make_shared<PolynomialFactory4<T, blas_impl>>(n_, blas_rt_, timer_);
            dmp_ = std::make_unique<TRS4Niklasson<blas_impl>>();
            break;
        }
    }

#ifdef _CUDA
    template <typename blas_impl>
    void DensityPurifier<blas_impl>::SetSchemeMixed(const PurificationMethod PurificationType)
    {
        switch (PurificationType)
        {
        case PURIFICATION_TYPE_SP2:
            poly_ = std::make_shared<Mixed::PolynomialFactory2<blas_impl>>(n_, blas_rt_, timer_);
            dmp_ = std::make_unique<SP2Niklasson<blas_impl>>();
            break;
        case PURIFICATION_TYPE_SP2_ACC:
            poly_ = std::make_shared<Mixed::PolynomialFactory2<blas_impl>>(n_, blas_rt_, timer_);
            // uess_.reset(new OrbitalEnergyGuess(blas_rt_));
            dmp_ = std::make_unique<SP2NiklassonAccelerated<blas_impl>>(guess_, timer_);
            break;
        case PURIFICATION_TYPE_TRS4:
            poly_ = std::make_shared<Mixed::PolynomialFactory4<blas_impl>>(n_, blas_rt_, timer_);
            dmp_ = std::make_unique<TRS4Niklasson<blas_impl>>();
            break;
        }
    }
#endif

    template <>
    DensityPurifier<cpuBLAS::cpu_BLAS>::~DensityPurifier()
    {
    
    };


    /// @brief Set transformation matrix to class variable
    /// @param X
    template <typename blas_impl>
    void DensityPurifier<blas_impl>::SetTransformation(const double *X)
    {
        trafo_->SetTransformationMatrix(X);
    };

    /// @brief Set vector containing eigenvalues of the Fockian
    /// @param oen
    template <typename blas_impl>
    void DensityPurifier<blas_impl>::SetOrbitalEnergies(const double *oen)
    {
        // guess_.reset(new OrbitalEnergyGuess(blas_rt_));
        Vector<double> vec(n_, oen);
        guess_->GetOrbitalEnergies(vec);
    };

    /// @brief Set vector containing eigenvalues of the Fockian
    /// @param Fock
    template <>
    void DensityPurifier<cpuBLAS::cpu_BLAS>::SetFock(const double *Fock)
    {
        cpuBLAS::CopyVectors(F_.size(), Fock, F_.data());
    };



    /// @brief Set vector containing eigenvalues of the Fockian
    /// @param Fock
    template <>
    void DensityPurifier<cpuBLAS::cpu_BLAS>::GetDens(double *Dens)
    {
        cpuBLAS::CopyVectors(D_.size(), D_.data(), Dens);
    };


    /// @brief add an etry to teh timer through the class
    /// @param str : Label of timer entry
    template <typename blas_impl>
    void DensityPurifier<blas_impl>::AddEntryTimer(std::string str)
    {
        timer_->push(str);
    };

    /// @brief Stop lasttimer entry
    template <typename blas_impl>
    void DensityPurifier<blas_impl>::StopTimer()
    {
        timer_->pop();
    };

    template <>
    void DensityPurifier<cpuBLAS::cpu_BLAS>::checkGPUmem() {

    };
#ifdef _CUDA
    template <>
    DensityPurifier<gpuBLAS::gpu_BLAS>::~DensityPurifier()
    {
        F_.deallocateGPU(*blas_rt_);
        D_.deallocateGPU(*blas_rt_);
    };


    /// @brief Set vector containing eigenvalues of the Fockian
    /// @param Fock
    template <>
    void DensityPurifier<gpuBLAS::gpu_BLAS>::SetFock(const double *Fock)
    {
        cpuBLAS::CopyVectors(F_.size(), Fock, F_.data());
        F_.updateGPUvalues(*blas_rt_);
    };    
    
    /// @brief Set vector containing eigenvalues of the Fockian
    /// @param Fock
    template <>
    void DensityPurifier<gpuBLAS::gpu_BLAS>::GetDens(double *Dens)
    {
        D_.copy2host(*blas_rt_);
        blas_rt_->synchronize();
        cpuBLAS::CopyVectors(D_.size(), D_.data(), Dens);
    };

    template <>
    void DensityPurifier<gpuBLAS::gpu_BLAS>::checkGPUmem()
    {
        if (first_iter)
        {
            blas_rt_->check_mem(n_ * n_ * 10 * sizeof(double));
            trafo_->fast_ = true;
            if (blas_rt_->device_id() == -1)
            {
                trafo_->fast_ = false;
                blas_rt_->check_mem(n_ * n_ * 6 * sizeof(double));
                if (blas_rt_->device_id() == -1)
                    throw std::runtime_error("Not enough GPU memory.");
            }
            first_iter = false;
        }
        else
        {
            if (trafo_->fast_)
            {
                blas_rt_->check_mem(n_ * n_ * 7 * sizeof(double));
            }
            else
            {
                blas_rt_->check_mem(n_ * n_ * 3 * sizeof(double));
                if (blas_rt_->device_id() == -1)
                    throw std::runtime_error("Not enough GPU memory.");
            }
        }
    };
#endif

    template <typename blas_impl>
    void DensityPurifier<blas_impl>::GetDensityAO(const double *Fock, double *Dens, const double ElNum)
    {
        this->checkGPUmem();
        if (this->ctx->prlevel > 0)
            ctx->message("Number of electrons: " + std::to_string(ElNum));
        elnum_ = ElNum;
        // create Matrix objects based on given pointers for convenience
        SetFock(Fock);
        // Transform Fock matrix to MO basis
        trafo_->TransformAO2MO(F_);
        // Get initial guess Density
        guess_->GetInitialDensity(F_, D_, this);
        // Set Density Guess to method class and potentially transfer to GPU
        poly_->SetDensity(D_);
        // Purify the density
        int nmatmul;
        nmatmul = this->dmp_->Purify(this->ctx, poly_, this->elnum_);

        // Check if the purifcation converged within the given iterations
        if ((nmatmul) < this->ctx->maxiter-1)
        {
            if (this->ctx->prlevel > 0)
                this->ctx->message("| Density matrix purification finished after a total of " + std::to_string(nmatmul) + " matrix multiplies\n");
        }
        else
        {
            this->ctx->error("| Density matrix not purified within a total of " + std::to_string(nmatmul) + " matrix multiplies\n");
        }
      
        // Retrieve Density Matrix from method object
        poly_->GetDensity(D_);
        // Transform Density to AO basis
        trafo_->TransformMO2AO(D_);
        GetDens(Dens);
    }
}