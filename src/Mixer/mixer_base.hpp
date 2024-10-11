/** \file    mixer_base.hpp *
 *
 * \brief   Electronic mixer base class
 *
 * \details This file contains generic methods for the electronic mixers
 *
 * \author  Mark Heezen & Pit Steinbach
 *
 * \date    09/09/2024
 *
 */

#ifndef MIXER_BASE_H
#define MIXER_BASE_H
#include "mixer.hpp"

namespace Mixers
{
    template <typename T, typename blas_impl, typename io_prec>
    class MixerBase : public Mixer
    {
    protected:
        using Run = typename std::conditional<std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value, CPURuntime, CudaRuntime>::type;
        using Timer_ = typename std::conditional<std::is_same<blas_impl, cpuBLAS::cpu_BLAS>::value, CPUTimer, GPUTimer>::type;

    public:
        MixerBase(const int ndim, const int memory, const double alpha, const int nao);
        ~MixerBase();

        void GetData(Vector<io_prec> &qvec) override;
        void SetData(Vector<io_prec> &qvec) override;
        void DiffData(Vector<io_prec> &qvec) override;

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