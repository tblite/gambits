#include "sygvd.hpp"

namespace gpusolver
{
    /// @brief Constructor for SYGVD 
    /// @tparam T numeric precision
    /// @param ndim 
    /// @param coeff 
    template<typename T>
    cuSolverSYGVD<T>::cuSolverSYGVD(const int ndim, size_t coeff) :
        GPUSolver(coeff), cudart_(true), ndim_{ndim}, 
        Fock_(Shape(ndim, ndim)), scratch_(Shape(ndim_, ndim_), cudart_), Dens_(Shape(ndim, ndim)),
        Overlap_(Shape(ndim, ndim)), oen_(Shape(ndim, 1)), focc_(ndim)
    {   
        //cudart_.createStream();
        Fock_.allocateGPU(cudart_);
        Overlap_.allocateGPU(cudart_);
        oen_.allocateGPU(cudart_);
        prep_(Fock_.gpu_data(), Overlap_.gpu_data(), oen_.gpu_data());
        work_ = Vector<T>((size_t)lwork_, cudart_); 
        work_.allocateGPU(cudart_);
        scratch_.allocateGPU(cudart_);
        Dens_.allocateGPU(cudart_);
        focc_.allocateGPU(cudart_);
        cusolvRT_.setStream(cudart_.getStream());
    }

    template<typename T>
    cuSolverSYGVD<T>::~cuSolverSYGVD()
    {
        work_.deallocateGPU(cudart_);
        info_.deallocateGPU(cudart_);
        Fock_.deallocateGPU(cudart_);
        Overlap_.deallocateGPU(cudart_);
        oen_.deallocateGPU(cudart_);
        scratch_.deallocateGPU(cudart_);
        Dens_.deallocateGPU(cudart_);
        focc_.deallocateGPU(cudart_);
        //info_.release_gpu_ptr();
        //timer.print_entries();
    } 

    template<typename T>
    int cuSolverSYGVD<T>::Solve(T* Fock, const T* Overlap, T* orbitalEnergies)
    {
        timer.push("Copying");
        //copy incoming pointer to allocated buffer
        
        cpu::CopyVectors(Fock_.size(), Fock, Fock_.data());
        Fock_.updateGPUvalues(cudart_);
        cpu::CopyVectors(Overlap_.size(), Overlap, Overlap_.data());
        //cpu::CopyVectors(oen_.size(), orbitalEnergies, oen_.data());
        //async copy to device
        Overlap_.updateGPUvalues(cudart_);
        oen_.copy2device(cudart_);
        info_.copy2device(cudart_);
        timer.pop();

        timer.push("Solving");
        solve_(Fock_.gpu_data(), Overlap_.gpu_data(), oen_.gpu_data());
        timer.pop();
        timer.push("Copying back");
        info_.copy2host(cudart_);
        oen_.copy2host(cudart_);
        if (return_coeff_) 
        {
            Fock_.copy2host(cudart_);
            cudart_.synchronize();
            cpu::CopyVectors(Fock_.size(), Fock_.data(), Fock);
        }
        cudart_.synchronize();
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
        cpu::CopyVectors(Dens_.size(), Density, Dens_.data());
        Fock_.copy2device(cudart_);
        
        //rename routine
        gpuBLAS::Hadamard(cudart_, Fock_, focc_, scratch_);
        Dens_.copy2device(cudart_);
        gpuBLAS::MatrixMatrixProduct(cudart_, scratch_, Fock_, Dens_, 1.0, 0.0, "N", "T");
        Dens_.copy2host(cudart_);
        cudart_.synchronize();
        cpu::CopyVectors(Dens_.size(), Dens_.data(), Density); 
        timer.pop();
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
