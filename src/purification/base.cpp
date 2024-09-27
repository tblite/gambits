#include "base.hpp"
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
    DensityPurifierBase::DensityPurifierBase(const size_t ndim, const PurificationMethod Type, const PurificationRunmode Mode, const PurificationPrecision Precision) 
    : n_{ndim}, n2_{ndim * ndim}, X_(Shape(ndim, ndim)),F_(Shape(ndim, ndim)), D_(Shape(ndim, ndim)) 
    {
        switch(Mode)
        {
        case PURIFICATION_RUN_CPU:
            std::cout << "Run on CPU" << std::endl;
            timer_ = std::make_shared<CPUTimer>();
            blas_rt_ = std::make_shared<CPURuntime>();
            trafo_ = std::make_unique<AOMOTransformerPure<cpuBLAS::cpu_BLAS>>(ndim, blas_rt_,timer_);
            guess_ = std::make_shared<Gershgorin>(ndim, blas_rt_);
            switch(Precision)
            {
                case PURIFICATION_PRECISION_FP32:
                    this->SetScheme<float, cpuBLAS::cpu_BLAS>(Type);
                    break;
                case PURIFICATION_PRECISION_FP64:
                    this->SetScheme<double, cpuBLAS::cpu_BLAS>(Type);
                    break;
                case PURIFICATION_PRECISION_MIXED:
                    trafo_.reset(new AOMOTransformerIncremental<cpuBLAS::cpu_BLAS>(ndim, blas_rt_,timer_));
                    this->SetScheme<double, cpuBLAS::cpu_BLAS>(Type);
                    break;
            }
            break;
        case PURIFICATION_RUN_GPU:
#ifdef _CUDA
            //std::cout << "Run on GPU" << std::endl;
            timer_ = std::make_shared<CPUTimer>();
            blas_rt_ = std::make_shared<CudaRuntime>(true);
            trafo_ = std::make_unique<AOMOTransformerPure<gpuBLAS::gpu_BLAS>>(ndim, blas_rt_,timer_);
            guess_ = std::make_shared<GershgorinGPU>(ndim, blas_rt_);
            cuda_rt_ = std::dynamic_pointer_cast<CudaRuntime>(blas_rt_);
            F_.allocateGPU(*cuda_rt_);
            D_.allocateGPU(*cuda_rt_);
            switch(Precision)
            {
                case PURIFICATION_PRECISION_FP32:
                    this->SetScheme<float, gpuBLAS::gpu_BLAS>(Type);
                    break;
                case PURIFICATION_PRECISION_FP64:
                    this->SetScheme<double, gpuBLAS::gpu_BLAS>(Type);
                    break;
                case PURIFICATION_PRECISION_MIXED:
                    trafo_.reset(new AOMOTransformerIncremental<gpuBLAS::gpu_BLAS>(ndim, blas_rt_,timer_));
                    this->SetSchemeMixed<gpuBLAS::gpu_BLAS>(Type);
                    break;
            }
#else
            throw std::runtime_error("Compiled wo. GPU capability.");
#endif
            break;

        }

        
    };
    
    template<typename T, typename blas_impl>
    void DensityPurifierBase::SetScheme<T, blas_impl>(const PurificationMethod PurificationType)
    {
        switch(PurificationType)
        {
            case PURIFICATION_TYPE_SP2:
                poly_ = std::make_shared<PolynomialFactory2<T,blas_impl>>(n_, blas_rt_, timer_);
                //uess_.reset(new OrbitalEnergyGuess(blas_rt_));
                dmp_ = std::make_unique<SP2Niklasson>();
                break;
            case PURIFICATION_TYPE_SP2_ACC:
                poly_ = std::make_shared<PolynomialFactory2<T,blas_impl>>(n_, blas_rt_, timer_);
                //uess_.reset(new OrbitalEnergyGuess(blas_rt_));
                dmp_ = std::make_unique<SP2NiklassonAccelerated>(guess_, timer_);
                break;
            case PURIFICATION_TYPE_TRS4:
                poly_ = std::make_shared<PolynomialFactory4<T,blas_impl>>(n_, blas_rt_, timer_);
                dmp_ = std::make_unique<TRS4Niklasson>();
                break;
        }
    }

    template<typename blas_impl>
    void DensityPurifierBase::SetSchemeMixed<blas_impl>(const PurificationMethod PurificationType)
    {
        switch(PurificationType)
        {
            case PURIFICATION_TYPE_SP2:
                poly_ = std::make_shared<Mixed::PolynomialFactory2<blas_impl>>(n_, blas_rt_, timer_);
                dmp_ = std::make_unique<SP2Niklasson>();
                break;
            case PURIFICATION_TYPE_SP2_ACC:
                poly_ = std::make_shared<Mixed::PolynomialFactory2<blas_impl>>(n_, blas_rt_, timer_);
                //uess_.reset(new OrbitalEnergyGuess(blas_rt_));
                dmp_ = std::make_unique<SP2NiklassonAccelerated>(guess_,timer_);
                break;
            case PURIFICATION_TYPE_TRS4:
                poly_ = std::make_shared<Mixed::PolynomialFactory4<blas_impl>>(n_, blas_rt_, timer_);
                dmp_ = std::make_unique<TRS4Niklasson>();
                break;
        }
    }
    /// @brief Constructor for base class
    /// @param ndim : dimension = nmo
    /// @param nP : maximal exponent of Density Matrix needed
    DensityPurifierBase::~DensityPurifierBase()
    {
#ifdef _CUDA
        if (cuda_rt_)
        {
            F_.deallocateGPU(*cuda_rt_);
            D_.deallocateGPU(*cuda_rt_); 
        }
        
#endif
    };

    int DensityPurifierBase::Purify()
    {
        return this->dmp_->Purify(this->ctx, poly_, this->elnum_);
    };

    /// @brief Set transformation matrix to class variable
    /// @param X
    void DensityPurifierBase::SetTransformation(const double *X)
    {
        trafo_->SetTranformationMatrix(X);
    };

    /// @brief Set vector containing eigenvalues of the Fockian
    /// @param oen
    void DensityPurifierBase::SetOrbitalEnergies(const double *oen)
    {
        //guess_.reset(new OrbitalEnergyGuess(blas_rt_));
        Vector<double> vec(n_, oen);
        guess_->GetOrbitalEnergies(vec);
    };

    /// @brief Set vector containing eigenvalues of the Fockian
    /// @param Fock
    void DensityPurifierBase::SetFock(const double *Fock)
    {
        cpuBLAS::CopyVectors(F_.size(), Fock, F_.data());
#ifdef _CUDA
        if (cuda_rt_)
        {
            F_.updateGPUvalues(*cuda_rt_);
        }   
#endif
    };

    void DensityPurifierBase::GetInitialDensity()
    {   
        guess_->GetInitialDensity(F_, D_, this);
        
    }

    /// @brief print the timings
    void DensityPurifierBase::printTimings()
    {
        timer_->print_entries();
    }

    /// @brief add an etry to teh timer through the class
    /// @param str : Label of timer entry
    void DensityPurifierBase::AddEntryTimer(std::string str)
    {
        timer_->push(str);
    };

    /// @brief Stop last timer entry
    void DensityPurifierBase::StopTimer()
    {
        timer_->pop();
    };

    /// @brief Return the shape of the Density matrices
    /// @return Shape object with density matrix dimensions
    Shape DensityPurifierBase::getShape()
    {
        return Shape(n_, n_);
    };
    
    void DensityPurifierBase::SetDensity()
    {
        if (cuda_rt_)
        {
            D_.copy2host(*cuda_rt_);
            cuda_rt_->synchronize();
        }   
        poly_->SetDensity(D_);
    };

    void DensityPurifierBase::GetDensity()
    {
        poly_->GetDensity(D_);  
    };

    void DensityPurifierBase::TransformAO2MO()
    {
        trafo_->TransformAO2MO(F_);
        if (cuda_rt_)
        {
            F_.copy2host(*cuda_rt_);
            cuda_rt_->synchronize();
        }   
    };

    void DensityPurifierBase::TransformMO2AO(double *Dens)
    {
        trafo_->TransformMO2AO(D_);
        if (cuda_rt_)
        {
            D_.copy2host(*cuda_rt_);
            cuda_rt_->synchronize();
        }   
        cpuBLAS::CopyVectors(D_.size(), D_.data(), Dens);
    };

    void DensityPurifierBase::Reset()
    {
        trafo_->Reset();
    }
}