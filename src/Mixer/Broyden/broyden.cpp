#include "../mixer.hpp"
#include "../mixer_base.hpp"
#include "broyden.hpp"
#include <vector>
#include <memory>

namespace Mixers
{
    using namespace cpuBLAS;
#ifdef _CUDA
    using namespace gpuBLAS;
#endif

    template <typename T, typename blas_impl>
    Broyden<T, blas_impl>::Broyden(const int ndim, const int memory, const double alpha, const int nao)
        : MixerBase<T, blas_impl,T>(ndim, memory, alpha, nao)
    {}

    template <typename T, typename blas_impl>
    void Broyden<T, blas_impl>::Next(int iter)
    {
        if (iter == 2)
        {
            CopyVectors(*(this->blas_rt_), this->dq_, dqlast_);
            CopyVectors(*(this->blas_rt_), this->q_, qlast_);
            AddVectors(*(this->blas_rt_), alpha_, this->dq_, this->q_);

            Reset();

            return;
        }

        // create omega (weight) for the current iteration
        const int itn = iter - 2;
        const int it1 = (itn - 1) % memory_;

        omega_[it1] = std::sqrt(InnerVectorProduct(*(this->blas_rt_), this->dq_, this->dq_));
        omega_[it1] = (omega_[it1] > wfac_ / maxw_) ? wfac_ / omega_[it1] : maxw_;
        omega_[it1] = std::max(omega_[it1], minw_);

        // Build dF(iter-1)
        this->timer_->push("Build dF");
        CopyVectors(*(this->blas_rt_), this->dq_, df_vec);
        AddVectors(*(this->blas_rt_), -1, dqlast_, this->dq_);
        SwapVectors(*(this->blas_rt_), this->dq_, df_vec);

        T inv = std::max((T)(sqrt(InnerVectorProduct(*(this->blas_rt_), df_vec, df_vec))), std::numeric_limits<T>::epsilon());
        inv = 1.0 / inv;
        ScaleVector(*(this->blas_rt_), inv, df_vec);

        df_.push_back(df_vec);
        this->timer_->pop(); // Build dF

        // Build A and c
        this->timer_->push("Build A and c");
        const int dim = std::min(memory_, itn);
        Matrix<T> c = Matrix<T>(Shape(dim, 1));
        int i = 0;

        for (int j = std::max(0, itn - memory_); j < itn; j++)
        {
            i = j % memory_;

            A_(i, it1) = InnerVectorProduct(*(this->blas_rt_), df_[j], df_vec);
            c(i, 0) = omega_[i] * InnerVectorProduct(*(this->blas_rt_), df_[j], this->dq_);
        }
        this->timer_->pop(); // Build A and c

        // Build beta from a and omega
        this->timer_->push("Build beta from A and omega");
        LowTriMatrix<T> beta(Shape(dim, dim));

        for (int j = std::max(0, itn - memory_); j < itn; j++)
        {
            int i = j % memory_;
            for (int k = i; k < dim; k++)
            {
                beta(k, i) = omega_[k] * omega_[i] * A_(k, i);
            }
            beta(i, i) += omega0_ * omega0_;
        }
        this->timer_->pop(); // Build beta from A and omega

        this->timer_->push("Solve for coefficients");
        SolveSymSysLinEquations(beta, c);
        this->timer_->pop(); // Solve for coefficients

        // Build |u>
        this->timer_->push("Build |u>");
        CopyVectors(*(this->blas_rt_), this->q_, u_vec);
        AddVectors(*(this->blas_rt_), -1, qlast_, u_vec);
        ScaleVector(*(this->blas_rt_), inv, u_vec);
        AddVectors(*(this->blas_rt_), alpha_, df_vec, u_vec);
        u_.push_back(u_vec);
        this->timer_->pop(); // Build |u>

        // update charges and deltas
        CopyVectors(*(this->blas_rt_), this->dq_, dqlast_);
        CopyVectors(*(this->blas_rt_), this->q_, qlast_);

        // calculate new charges
        this->timer_->push("Calculate new charges");
        this->ComputeNewQ(itn,c);
        this->timer_->pop(); // Calculate new charges

        Reset();
        // this->timer_->print_entries();
    }

    template <typename T, typename blas_impl>
    float Broyden<T, blas_impl>::Error(float dummy, int iter)
    {
        return FrobeniusNorm(*(this->blas_rt_), this->dq_) * std::sqrt(1.0 / ndim_);
    }

    template <typename T, typename blas_impl>
    double Broyden<T, blas_impl>::Error(double dummy, int iter)
    {
        return FrobeniusNorm(*(this->blas_rt_), this->dq_) * std::sqrt(1.0 / ndim_);
        ;
    }

    template <typename T, typename blas_impl>
    Broyden<T, blas_impl>::~Broyden()
    {
    }

    template <>
    void Broyden<double, cpu_BLAS>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
    };

    template <>
    void Broyden<float, cpu_BLAS>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
    };

 template <>
    void Broyden<double, cpu_BLAS>::ComputeNewQ(int itn, Matrix<double>& c)
    {
        AddVectors(*(this->blas_rt_), alpha_, this->dq_, this->q_);

        int i=0;
        for (int j = std::max(0, itn - memory_); j < itn; j++)
        {
            i = j % memory_;
            AddVectors(*(this->blas_rt_), -omega_[i] * c(i, 0), u_[j], this->q_);
        }
    };

    template <>
    void Broyden<float, cpu_BLAS>::ComputeNewQ(int itn,  Matrix<float>& c)
    {
        AddVectors(*(this->blas_rt_), alpha_, this->dq_, this->q_);

        int i=0;
        for (int j = std::max(0, itn - memory_); j < itn; j++)
        {
            i = j % memory_;
            AddVectors(*(this->blas_rt_), -omega_[i] * c(i, 0), u_[j], this->q_);
        }
    };

#ifdef _CUDA

    template <>
    void Broyden<double, gpu_BLAS>::ComputeNewQ(int itn, Matrix<double>& c)
    {
        AddVectors(*(this->blas_rt_), alpha_, this->dq_, this->q_);

        c.copy2host(*(this->blas_rt_));

        int i=0;
        for (int j = std::max(0, itn - memory_); j < itn; j++)
        {
            i = j % memory_;
            AddVectors(*(this->blas_rt_), -omega_[i] * c(i, 0), u_[j], this->q_);
        }
    };

    template <>
    void Broyden<float, gpu_BLAS>::ComputeNewQ(int itn, Matrix<float>& c)
    {
        AddVectors(*(this->blas_rt_), alpha_, this->dq_, this->q_);
        c.copy2host(*(this->blas_rt_));

        int i=0;
        for (int j = std::max(0, itn - memory_); j < itn; j++)
        {
            i = j % memory_;
            AddVectors(*(this->blas_rt_), -omega_[i] * c(i, 0), u_[j], this->q_);
        }
    };

    template <>
    void Broyden<double, gpu_BLAS>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
        q_.copy2host(*(this->blas_rt_));
        dq_.copy2host(*(this->blas_rt_));
    };

    template <>
    void Broyden<float, gpu_BLAS>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
        q_.copy2host(*(this->blas_rt_));
        dq_.copy2host(*(this->blas_rt_));
    };

    template class Broyden<float, gpu_BLAS>;
    template class Broyden<double, gpu_BLAS>;
#endif
    template class Broyden<float, cpu_BLAS>;
    template class Broyden<double, cpu_BLAS>;

}