/** \file    mixer_base.hpp *
 *
 * \brief   Electronic mixer base class
 *
 * \details This file contains generic methods for the electronic mixers
 *
 * \author  Mark Heezen & Pit Steinbach
 *
 * \date    14/09/2024
 *
 */

#ifndef MIXER_BASE_H
#define MIXER_BASE_H
#include "mixer.hpp"

namespace Mixers
{
    template <typename T, typename blas_impl, typename io_prec>
    class MixerBase : public Mixer, public TensorFactory<blas_impl>
    {
    public:
        using Run = typename TensorFactory<blas_impl>::RunTime;
        using Timer_ = typename TensorFactory<blas_impl>::Timer;
        template <typename U>
        using Vector = typename TensorFactory<blas_impl>::template Vector<U>;
        template <typename U>
        using Matrix = typename TensorFactory<blas_impl>::template Matrix<U>;

    public:
        MixerBase(const int ndim, const int memory, const double alpha, const int nao);
        ~MixerBase();

        void GetData(ContextType* ctx, io_prec *qvec, const int size) override;
        void DiffData(ContextType* ctx, const io_prec *qvec, const int size) override;
        void GetTimings(ContextType* ctx) override;
    protected:
        void UpdateGPUBuffer(Vector<T> &vec);
        void Copy2host(Vector<T> &vec);
        void UpdateGPUBuffer(Matrix<T> &mat);
        void Copy2host(Matrix<T> &mat);

    protected:
        int ndim_;
        int memory_;
        double alpha_;
        int nao_;
        int iget_ = 0;
        int iset_ = 0;
        int idiff_ = 0;

        std::shared_ptr<Run> blas_rt_;
        std::unique_ptr<Timer> timer_;

        // interacts with the outside world
        Vector<T> q_ = Vector<T>(ndim_, 0.0);
        Vector<T> dq_ = Vector<T>(ndim_, 0.0);
    };
}
#endif // MIXER_BASE_H