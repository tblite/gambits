#include "sygvd.hpp"
#include "cusolver_runtime.hpp"

namespace gpusolver
{
    /// @brief Constructor for SYGVD 
    /// @tparam T numeric precision
    /// @param ndim 
    /// @param coeff 
    template<typename T>
    cuSolverSYGVD<T>::cuSolverSYGVD(const int ndim, size_t coeff) :
        GPUSolver(coeff), ndim_{ndim}
    {
        cudart_.enableAsyncCopy();
        cusolvRT_.setStream(cudart_.getStream());
    }

    template<typename T>
    cuSolverSYGVD<T>::~cuSolverSYGVD()
    {
        Fock_.release_gpu_ptr();
        work_.release_gpu_ptr();
        //info_.release_gpu_ptr();
        //timer.print_entries();
    } 

    template<typename T>
    int cuSolverSYGVD<T>::Solve(T* Fock, const T* Overlap, T* orbitalEnergies)
    {
        timer.push("Copying");
        Fock_ = Matrix<T>(Shape(ndim_, ndim_), Fock, false);
        Matrix<T> S(Shape(ndim_, ndim_), Overlap);
        Matrix<T> oen(Shape(ndim_, 1), orbitalEnergies, false);
        Fock_.copy2device(cudart_);
        S.copy2device(cudart_);
        oen.copy2device(cudart_);
        info_.copy2device(cudart_);
        timer.pop();

        timer.push("Prepare");
        
        prep_(Fock_.gpu_data(), S.gpu_data(), oen.gpu_data());
        timer.pop();

        
        work_ = Vector<T>(lwork_);
        timer.push("Copy small");
        work_.copy2device(cudart_);
        timer.pop();
        cudart_.synchronize();

        timer.push("Solving");
        solve_(Fock_.gpu_data(), S.gpu_data(), oen.gpu_data());
        timer.pop();

        timer.push("Copying back");
        info_.copy2host(cudart_);
        if (return_coeff_) 
        {
            Fock_.copy2host(cudart_);
        }
        oen.copy2host(cudart_);
        cudart_.synchronize();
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
        Matrix<T> scratch(Shape(ndim_, ndim_));
        Vector<T> focc_(ndim_, focc);
        Matrix<T> Dens(Shape(ndim_, ndim_), Density, false);
        scratch.copy2device(cudart_);
        focc_.copy2device(cudart_);
        Fock_.copy2device(cudart_);
        Dens.copy2device(cudart_);
        cudart_.synchronize();
        //rename routine
        gpuBLAS::Hadamard(cudart_, Fock_, focc_, scratch);
        gpuBLAS::MatrixMatrixProduct(cudart_, scratch, Fock_, Dens, 1.0, 0.0, "N", "T");
        Dens.copy2host(cudart_);
        cudart_.synchronize();
        timer.pop();
    }

    template<typename T>
    void cuSolverSYGVD<T>::GetDensity(const T* coeff, const T* focc, T* Density)
    {
        Fock_ = Matrix<T>(Shape(ndim_, ndim_), coeff);
        this->GetDensity(focc, Density);
    }

    template class cuSolverSYGVD<float>;
    template class cuSolverSYGVD<double>;

} // namespace gpusolver
