/** \file    diis.hpp *
 *
 * \brief   Electronic mixer DIIS
 *
 * \details This file contains a modified version of Direct Inversion in the Iterative Subspace (DIIS) electronic mixing.
 *
 * \author  Mark Heezen & Pit Steinbach
 *
 * \date    14/09/2024
 *
 */

#ifndef DIIS_H
#define DIIS_H
#include "../mixer.hpp"
#include "../mixer_base.hpp"

namespace Mixers
{
    template <typename T, typename blas_impl, typename io_prec>
    class DIIS : public MixerBase<T, blas_impl, io_prec>
    {
    private:
        template <typename U>
        using Vector = typename TensorFactory<blas_impl>::template Vector<U>;
        template <typename U>
        using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;
        template <typename U>
        using LowTriMatrix = typename TensorFactory<blas_impl>::template LowTriMatrix<U>;

    public:
        DIIS(const int ndim, const int memory, const double alpha, const int nao);
        ~DIIS();

        void Next(ContextType* ctx, const int inter, const io_prec *density) override;
        io_prec Error(ContextType* ctx, io_prec dummy, const int iter) override;
        void SetData(ContextType* ctx, const io_prec *q, const int size) override;
        void ConstructError();
        void SetOverlap(ContextType* ctx, const io_prec *overlap) override;
        void Reset();

    private:
        using MixerBase<T, blas_impl, io_prec>::ndim_;
        using MixerBase<T, blas_impl, io_prec>::memory_;
        using MixerBase<T, blas_impl, io_prec>::alpha_;
        using MixerBase<T, blas_impl, io_prec>::nao_;

        int dim_;
        int simcount_ = 0;
        int dependency_place_;
        int it1_;

        bool first_ = true;
        bool dependency_ = false;

        Matrix<T> Fock1_ = Matrix<T>(Shape(nao_, nao_));
        Matrix<T> Fock_ = Matrix<T>(Shape(nao_, nao_));
        Matrix<T> Density_ = Matrix<T>(Shape(nao_, nao_));
        Matrix<T> Overlap_ = Matrix<T>(Shape(nao_, nao_));
        Matrix<T> temp_ = Matrix<T>(Shape(nao_, nao_));
        Matrix<T> temp2_ = Matrix<T>(Shape(nao_, nao_));

        Matrix<T> Error_ = Matrix<T>(Shape(nao_, nao_));

        std::vector<Matrix<T>> E_ = std::vector<Matrix<T>>(memory_, Matrix<T>(Shape(nao_, nao_)));
        std::vector<Vector<T>> Q_ = std::vector<Vector<T>>(memory_, Vector<T>(nao_ *nao_));

        LowTriMatrix<T> B_ = LowTriMatrix<T>(Shape(memory_ + 1, memory_ + 1), 0.0);
        LowTriMatrix<T> Bcopy_ = LowTriMatrix<T>(Shape(memory_ + 1, memory_ + 1), 0.0);
        Matrix<T> c_ = Matrix<T>(Shape(memory_ + 1, 1), 0.0);
    };
}
#endif // DIIS_H