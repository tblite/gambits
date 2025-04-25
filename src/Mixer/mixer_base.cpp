#include "../../include/mixers.h"
#include "mixer.hpp"
#include "mixer_base.hpp"
#include <vector>

namespace Mixers
{
    using namespace cpuBLAS;
#ifdef _CUDA
    using namespace gpuBLAS;
#endif

    template <typename T, typename blas_impl, typename io_prec>
    MixerBase<T, blas_impl, io_prec>::MixerBase(const int ndim, const int memory, const double alpha, const int nao)
        : ndim_(ndim), memory_(memory), alpha_(alpha), nao_(nao)
    {
        blas_rt_ = std::make_shared<Run>();
        timer_ = std::make_unique<Timer_>();
    }

    template <typename T, typename blas_impl, typename io_prec>
    MixerBase<T, blas_impl, io_prec>::~MixerBase()
    {
    }

    // All functions will be executed on the CPU, since it will be ineficient to perform for various small vectors on the GPU
    template <typename T, typename blas_impl, typename io_prec>
    void MixerBase<T, blas_impl, io_prec>::GetData(io_prec *q, const int size)
    {
        timer_->push("Get Data");
        Vector<io_prec> qvec(size, q, false);
        cpuBLAS::CopyVectors(qvec.size(), &q_[iget_], qvec.data());
        iget_ += qvec.size();
        timer_->pop(); // Get Data
    }

    template <typename T, typename blas_impl, typename io_prec>
    void MixerBase<T, blas_impl, io_prec>::SetData(const io_prec *q, const int size)
    {
        timer_->push("Set Data");
        Vector<io_prec> qvec(size, q);
        cpuBLAS::CopyVectors(qvec.size(), qvec.data(), &q_[iset_]);
        iset_ += qvec.size();
        timer_->pop(); // Set Data
    }

    template <typename T, typename blas_impl, typename io_prec>
    void MixerBase<T, blas_impl, io_prec>::DiffData(const io_prec *q, const int size)
    {
        timer_->push("Diff Data");
        Vector<io_prec> qvec(size, q);
        cpuBLAS::CopyVectors(qvec.size(), qvec.data(), &dq_[idiff_]);
        cpuBLAS::AddVectors(qvec.size(), -1, &q_[idiff_], &dq_[idiff_]);
        idiff_ += qvec.size();
        timer_->pop(); // Diff Data
    }

    template <typename T, typename blas_impl, typename io_prec>
    inline void MixerBase<T, blas_impl, io_prec>::Copy2host(Vector<T> &vec)
    {
#ifdef _CUDA
        if constexpr (std::is_same<blas_impl, BLASwrap::gpuBLAS::gpu_BLAS>::value)
        {
            vec.copy2host(*this->blas_rt_);
            this->blas_rt_->synchronize();
        }
#endif
    };

    template <typename T, typename blas_impl, typename io_prec>
    inline void MixerBase<T, blas_impl, io_prec>::UpdateGPUBuffer(Vector<T> &vec)
    {
#ifdef _CUDA
        if constexpr (std::is_same<blas_impl, BLASwrap::gpuBLAS::gpu_BLAS>::value)
        {
            vec.updateGPUvalues(*this->blas_rt_);
            this->blas_rt_->synchronize();
        }
#endif
    };

    template <typename T, typename blas_impl, typename io_prec>
    inline void MixerBase<T, blas_impl, io_prec>::Copy2host(Matrix<T> &mat)
    {
#ifdef _CUDA
        if constexpr (std::is_same<blas_impl, BLASwrap::gpuBLAS::gpu_BLAS>::value)
        {
            mat.copy2host(*this->blas_rt_);
            this->blas_rt_->synchronize();
        }
#endif
    };

    template <typename T, typename blas_impl, typename io_prec>
    inline void MixerBase<T, blas_impl, io_prec>::UpdateGPUBuffer(Matrix<T> &mat)
    {
#ifdef _CUDA
        if constexpr (std::is_same<blas_impl, BLASwrap::gpuBLAS::gpu_BLAS>::value)
        {
            mat.updateGPUvalues(*this->blas_rt_);
            this->blas_rt_->synchronize();
        }
#endif
    };

#ifdef _CUDA
    template class MixerBase<float, gpu_BLAS, double>;
    template class MixerBase<double, gpu_BLAS, double>;
    template class MixerBase<float, gpu_BLAS, float>;
    template class MixerBase<double, gpu_BLAS, float>;
#endif
    template class MixerBase<float, cpu_BLAS, double>;
    template class MixerBase<double, cpu_BLAS, double>;
    template class MixerBase<float, cpu_BLAS, float>;
    template class MixerBase<double, cpu_BLAS, float>;

}
