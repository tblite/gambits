/** \file    broyden.hpp *
 *
 * \brief   Electronic mixer Broyden
 *
 * \details This file contains a modified version of Broyden electronic mixing.
 *
 * \author  Mark Heezen & Pit Steinbach
 *
 * \date    09/09/2024
 *
 */

#ifndef BROYDEN_H
#define BROYDEN_H
#include "../mixer.hpp"
#include "../mixer_base.hpp"

namespace Mixers
{
    template <typename T, typename blas_impl>
    class Broyden : public MixerBase<T, blas_impl, T>
    {
    private:
        template<typename U>
        using Vector = typename TensorFactory<blas_impl>::template Vector<U>;
        template<typename U>
        using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;   
        template<typename U>
        using LowTriMatrix = typename TensorFactory<blas_impl>::template LowTriMatrix<U>;    
    public:
        Broyden(const int ndim, const int memory, const double alpha, const int nao);
        ~Broyden();

        void SetData(ContextType* ctx, const T *qvec, const int size) override;
        void Next(ContextType* ctx, const int iter, const T *density) override;
        T Error(ContextType* ctx, T dummy, int iter) override;
        void Reset();

    private:
        using MixerBase<T, blas_impl, T>::ndim_;
        using MixerBase<T, blas_impl, T>::memory_;
        using MixerBase<T, blas_impl, T>::alpha_;
        using MixerBase<T, blas_impl, T>::nao_;

        T minw_ = 1.0;
        T maxw_ = 100000;
        T wfac_ = 0.01;
        T omega0_ = 0.01;

        // Can stay on GPU once set
        Vector<T> qlast_ = Vector<T>(ndim_);
        Vector<T> dqlast_ = Vector<T>(ndim_);

        // stays on CPU
        Vector<T> omega_ = Vector<T>(memory_);

        // stay on GPU
        Vector<T> df_vec = Vector<T>(ndim_);
        Vector<T> u_vec = Vector<T>(ndim_);

        // individual elements stay on GPU
        std::vector<Vector<T>> df_;
        std::vector<Vector<T>> u_;

        // Low Tri Matrix uses less memory for symmteric Matrices
        LowTriMatrix<T> A_ = LowTriMatrix<T>(Shape(memory_, memory_)); // stays on the CPU
    };
}
#endif // BROYDEN_H