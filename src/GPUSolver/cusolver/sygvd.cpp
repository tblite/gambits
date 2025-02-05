#include "sygvd.hpp"
#include "../../matrix-inverse/lapack/base.hpp"
#include "../../matrix-inverse/newton-schulz/base.hpp"
using namespace matrix_invert;
using namespace matrix_invert::lapack;
using namespace matrix_invert::newton_schulz;
namespace gpusolver
{
    /// @brief Constructor for SYGVD 
    /// @tparam T numeric precision
    /// @param ndim 
    /// @param coeff 
    template<typename T>
    cuSolverSYGVD<T>::cuSolverSYGVD(const int ndim, size_t coeff) :
        GPUSolver(coeff), cudart_(true), ndim_{ndim}, 
        Fock_(Shape(ndim, ndim)),
        scratch_(Shape(ndim_, ndim_), cudart_), 
        Dens_(Shape(ndim, ndim)),
        Overlap_(Shape(ndim, ndim)), 
        oen_(Shape(ndim, 1)), 
        focc_(ndim),
        info_(1,0), cusolvRT_{}, timer{}
    {   
        cudart_.setCriticalMemoryRatio(0.4);
        //we only need that later on
        cusolvRT_.setStream(cudart_.getStream());
        prep_(Fock_.gpu_data(), Overlap_.gpu_data(), oen_.gpu_data());
        work_ = MyVector<T>((size_t)lwork_, cudart_); 
        
        cudart_.check_mem((ndim*ndim*4+2*ndim)*sizeof(T)+lwork_+sizeof(T));
        if (cudart_.device_id() == -1)
        {
            throw std::runtime_error("Not enough GPU memory.");
        }
    }

    template<typename T>
    cuSolverSYGVD<T>::~cuSolverSYGVD()
    {   
    } 

    template<typename T>
    int cuSolverSYGVD<T>::Solve(T* Fock, const T* Overlap, T* orbitalEnergies)
    {
        timer.push("Copying");
        cudart_.check_mem((ndim_*ndim_*4+2*ndim_)*sizeof(T)+lwork_+sizeof(T));
        //copy incoming pointer to allocated buffer
        cpu::CopyVectors(Overlap_.size(), Overlap, Overlap_.data());
        //MyMatrix tmp_ = Overlap_;
        //std::shared_ptr<CPURuntime> cpu_rt = std::make_shared<CPURuntime>();

        //LAPACKInverterBase<T, cpu_BLAS> lapack(ndim_, cpu_rt);
        //lapack.SetMatrix(Overlap_.data());
        //lapack.InvertMatrix();
        //lapack.GetSQRTInvertedMatrix(Overlap_.data());

        //Overlap_.print();

        //NewtonSchulzInverterBase<T, cpu_BLAS> newton_(ndim_, 20, 1.0e-05, cpu_rt);
        //newton_.SetMatrix(tmp_.data());
        //newton_.InvertMatrix();
        //newton_.GetInvertedMatrix(tmp_.data());

        //tmp_.print();

        cpu::CopyVectors(Fock_.size(), Fock, Fock_.data());
        Fock_.updateGPUvalues(cudart_);
        cpu::CopyVectors(Overlap_.size(), Overlap, Overlap_.data());
        
        //async copy to device
        Overlap_.updateGPUvalues(cudart_);
        
        oen_.copy2device(cudart_);
        info_.copy2device(cudart_);
        timer.pop();

        timer.push("Solving");
        work_.allocateGPU(cudart_);
        solve_(Fock_.gpu_data(), Overlap_.gpu_data(), oen_.gpu_data());
        
        timer.pop();
        timer.push("Copying back");
        info_.copy2host(cudart_);
        oen_.copy2host(cudart_);
        cudart_.synchronize();

        if (return_coeff_) 
        {
            Fock_.copy2host(cudart_);
            cudart_.synchronize();
            cpu::CopyVectors(Fock_.size(), Fock_.data(), Fock);
        }

        if (cudart_.criticalMem())
        {
            work_.deallocateGPU(cudart_);
            //Fock_.copy2host(cudart_);
            Overlap_.deallocateGPU(cudart_);
            //Fock_.deallocateGPU(cudart_);
        }
        
        
        cpu::CopyVectors(oen_.size(), oen_.data(), orbitalEnergies);
        timer.pop();
        return info_.sum();
    }

    template<>
    void cuSolverSYGVD<float>::prep_(float* Fock, float* Overlap, float* OEnergies)
    {
        get_cusolv_error(cusolverDnSsygvd_bufferSize(cusolvRT_.getHandle(),
        itype_, jobz_, uplo_, ndim_, Fock, ndim_, Overlap, ndim_, OEnergies,
        &lwork_));
    }

    template<>
    void cuSolverSYGVD<double>::prep_(double* Fock, double* Overlap, double* OEnergies)
    {
        get_cusolv_error(cusolverDnDsygvd_bufferSize(cusolvRT_.getHandle(),
        itype_, jobz_, uplo_, ndim_, Fock, ndim_, Overlap, ndim_, OEnergies,
        &lwork_));
    }

    template<>
    void cuSolverSYGVD<float>::solve_(float* Fock, float* Overlap, float* OEnergies)
    {
        get_cusolv_error(cusolverDnSsygvd(cusolvRT_.getHandle(), itype_, jobz_, uplo_, ndim_, Fock, 
        ndim_, Overlap, ndim_, OEnergies, work_.gpu_data(), lwork_, info_.gpu_data()));
    }

    template<>
    void cuSolverSYGVD<double>::solve_(double* Fock, double* Overlap, double* OEnergies)
    {
        get_cusolv_error(cusolverDnDsygvd(cusolvRT_.getHandle(), itype_, jobz_, uplo_, ndim_, Fock, 
        ndim_, Overlap, ndim_, OEnergies, work_.gpu_data(), lwork_, info_.gpu_data()));
    }

    template<typename T>
    void cuSolverSYGVD<T>::GetDensity(const T* focc, T* Density)
    {
        timer.push("GetDensity");
        cpu::CopyVectors(focc_.size(), focc, focc_.data());
        focc_.updateGPUvalues(cudart_);
        //cpu::CopyVectors(Dens_.size(), Density, Dens_.data());
        Fock_.copy2device(cudart_);
        
        //rename routine
       
        gpuBLAS::Hadamard(cudart_, Fock_, focc_, scratch_);
        Dens_.copy2device(cudart_);
        gpuBLAS::MatrixMatrixProduct(cudart_, scratch_, Fock_, Dens_, 1.0, 0.0, "N", "T");
        if (cudart_.criticalMem())
        {
            Fock_.deallocateGPU(cudart_);
            scratch_.deallocateGPU(cudart_);
            focc_.deallocateGPU(cudart_);
        }
        
        Dens_.copy2host(cudart_);
        cudart_.synchronize();
        cpu::CopyVectors(Dens_.size(), Dens_.data(), Density); 
        timer.pop();
        cudart_.check_mem(1);
    }

    template<typename T>
    void cuSolverSYGVD<T>::GetDensity(const T* coeff, const T* focc, T* Density)
    {
        cpu::CopyVectors(Fock_.size(), coeff, Fock_.data());
        Fock_.updateGPUvalues(cudart_);
        this->GetDensity(focc, Density);
    }

    template class cuSolverSYGVD<float>;
    template class cuSolverSYGVD<double>;

} // namespace gpusolver
