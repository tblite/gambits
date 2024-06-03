#include "sygvd.hpp"

namespace gpusolver
{
    template<typename T>
    cuSolverSYGVD<T>::cuSolverSYGVD(const size_t ndim) :
        GPUSolver(), ndim_{ndim}
    {

    }

    template<typename T>
    cuSolverSYGVD<>::~cuSolverSYGVD()
    {

    } 

    template<typename T>
    void cuSolverSYGVD<T>::Solve(T* Fock, const T* Overlap, T* orbitalEnergies)
    {
        Matrix<T> F(Shape(ndim_, ndim_), Fock, false);
        Matrix<T> S(Shape(ndim_, ndim_), Overlap);
        Matrix<T> oen(Shape(ndim_, ndim_), orbitalEnergies, false);
        cudart_.enableAsyncCopy();
        F.copy2device(cudart_);
        S.copydevice(cudart_);
        oen.copy2device(cudart_);
        cudart_.synchronize();

        prep_(F.gpu_data(), S.gpu_data(), oen.gpu_data());

        work_ = Vector<T>(lwork_);
        work_.copy2device(cudart_);
        info_.copy2device(cudart_);
        cudart_.synchronize();

        get_cusolv_error(cusolverDnSsygvd(cusoolvRT_.getHandle(), itype_, jobz_, uplo_, ndim_, F.gpu_data(), 
        ndim_, S.gpu_data(), ndim_, oen.gpu_data(), work_.gpu_data(), lwork_, info_.gpu_data()));

        info_.copy2host(cudart_);
        F.copy2host(cudart_);
        oen.copy2host(cudart_);
        cudart_.synchronize();
    }

    template<>
    void cuSolverSYGVD<float>::prep_(float* Fock, float* Overlap, float* OEnergies)
    {
        get_cusolv_error(cusolverDnSsygvd_bufferSize(cusolvRT_.getHandle(),
        itype_, jobz_, uplo_, ndim_, Fock, ndim_, Overlap, ndim_, OEnergies,
        lwork_));
    }

    template<>
    void cuSolverSYGVD<double>::prep_(double* Fock, double* Overlap, double* OEnergies)
    {
        get_cusolv_error(cusolverDnDsygvd_bufferSize(cusolvRT_.getHandle(),
        itype_, jobz_, uplo_, ndim_, Fock, ndim_, Overlap, ndim_, OEnergies,
        lwork_));
    }

    template<>
    void cuSolverSYGVD<float>::solve_(float* Fock, float* Overlap, float* OEnergies)
    {
        get_cusolv_error(cusolverDnSsygvd(cusoolvRT_.getHandle(), itype_, jobz_, uplo_, ndim_, Fock, 
        ndim_, Overlap, ndim_, OEnergies, work_.gpu_data(), lwork_, info_.gpu_data()));
    }

    template<>
    void cuSolverSYGVD<double>::solve_(double* Fock, double* Overlap, double* OEnergies)
    {
        get_cusolv_error(cusolverDnDsygvd(cusoolvRT_.getHandle(), itype_, jobz_, uplo_, ndim_, Fock, 
        ndim_, Overlap, ndim_, OEnergies, work_.gpu_data(), lwork_, info_.gpu_data()));
    }

    template class cuSolverSYGVD<float>;
    template class cuSolverSYGVD<double>;

} // namespace gpusolver
