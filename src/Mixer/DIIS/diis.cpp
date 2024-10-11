#include "../mixer.hpp"
#include "../mixer_base.hpp"
#include "diis.hpp"
#include <vector>
#include <memory>

namespace Mixers
{
    using namespace cpuBLAS;
#ifdef _CUDA
    using namespace gpuBLAS;
#endif

    template <typename T, typename blas_impl, typename io_prec>
    DIIS<T, blas_impl, io_prec>::DIIS(const int ndim_, const int memory, const double alpha, const int nao)
        : MixerBase<T, blas_impl, io_prec>(ndim_, memory, alpha, nao)
    {}

    template <typename T, typename blas_impl, typename io_prec>
    void DIIS<T, blas_impl, io_prec>::SetFDS(const int iter, const io_prec *fock, const io_prec *density, const io_prec *overlap)
    {

        if (iter == 1)
        {
            CopyVectors(nao_ * nao_, fock, Fock1_.data());
        }
        else
        {

            CopyVectors(nao_*nao_, fock, Fock_.data());
            CopyVectors(nao_*nao_, density, Density_.data());
            CopyVectors(nao_*nao_, overlap, Overlap_.data());
            CopyVectors(nao_*nao_, fock, this->q_.data());

        }
    }

    template <typename T, typename blas_impl, typename io_prec>
    void DIIS<T, blas_impl, io_prec>::CalcError()
    {
        // Calculate SDF-FDS
        this->timer_->push("Calculate SDF-FDS");

        MatrixMatrixProduct(*(this->blas_rt_), Fock_, Density_, temp_, 1, 0, "N", "N");
        MatrixMatrixProduct(*(this->blas_rt_), temp_, Overlap_, temp2_, 1, 0, "N", "N");
        CopyVectors(*(this->blas_rt_), temp2_, temp_);
        AddMatrices(*(this->blas_rt_), temp_, temp2_, FDS_SDF, (T)1.0, (T)-1.0, "N", "T");

        this->timer_->pop(); // Calculate SDF-FDS
    }

    template <typename T, typename blas_impl, typename io_prec>
    void DIIS<T, blas_impl, io_prec>::Next(int iter)
    {

        const int itn = iter - 1;
        const int it1 = (itn - 1) % memory_;
        dim_ = std::min(memory_, itn) + 1;

        Q_[it1] = this->q_;
        DQ_[it1] = this->dq_;

        E_[it1] = FDS_SDF;

        // Construct B matrix
        this->timer_->push("Construct B matrix and solution vector");
        B_(it1 + 1, 0) = -1.0;
#pragma omp parallel for
        for (int j = 1; j < dim_; j++)
        {
            B_(it1 + 1, j) = cpu::FrobeniusInnerProduct(E_[it1], E_[j - 1]); // Doesn't exist for GPU yet
        }

        if (iter == 2)
        {
            double factor = 0.5;
            ScaleVector(*(this->blas_rt_), factor, this->q_);
            AddVectors(*(this->blas_rt_), 1 - factor, Fock1_, this->q_);
            Reset();
            return;
        }
        this->timer_->pop(); // Construct B matrix and solution vector

        // Construct solution vector
        ScaleVector(*(this->blas_rt_), 0.0, c_);
        c_(0, 0) = -1;

        // Solve system of equations
        this->timer_->push("Solve system of equations");
        if (itn < memory_)
        { // B is not full so a smaller matrix must be used for the LAPACK call
            LowTriMatrix<T> Bsmall(Shape(dim_, dim_), 0.0);
            Matrix<T> csmall(Shape(dim_, 1), 0.0);

#pragma omp parallel for
            for (int i = 0; i < dim_; i++)
            {
                for (int j = 0; j <= i; j++)
                {
                    Bsmall(i, j) = B_(i, j);
                }
            }
            CopyVectors(dim_, c_.data(), csmall.data());
            SolveSymSysLinEquations(Bsmall, csmall);
            CopyVectors(dim_, csmall.data(), c_.data());
        }
        else
        {
            CopyVectors(B_, Bcopy_);
            SolveSymSysLinEquations(Bcopy_, c_);
        }
        this->timer_->pop(); // Solve system of equations

        // Calculate new Fock matrix
        this->timer_->push("Calculate new Fock matrix");
        ScaleVector(*(this->blas_rt_), 0, this->q_);
        for (int i = 1; i < dim_; i++)
        {
            AddVectors(*(this->blas_rt_), static_cast<double>(c_(i, 0)), Q_[i - 1], this->q_);
        }
        this->timer_->pop(); // Construct new Fock matrix

        Reset();
        // this->timer_->print_entries();
    }

template <typename T, typename blas_impl, typename io_prec>
    io_prec DIIS<T, blas_impl, io_prec>::Error(io_prec dummy, int iter)
    {

        if (iter < 2)
        {
            return FrobeniusNorm(*(this->blas_rt_), this->dq_) * std::sqrt(1.0 / ndim_);
        }

        int index;
        index = IndexMaxFromVector(E_[(iter - 2) % memory_]);
        return E_[(iter - 2) % memory_].data()[index];

    }

    template <typename T, typename blas_impl, typename io_prec>
    DIIS<T, blas_impl, io_prec>::~DIIS()
    {
    }

    template <>
    void DIIS<double, cpu_BLAS, float>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
        ScaleVector(0.0, FDS_SDF);
    };

    template <>
    void DIIS<float, cpu_BLAS, float>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
        ScaleVector(0.0, FDS_SDF);
    };

    template <>
    void DIIS<double, cpu_BLAS, double>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
        ScaleVector(0.0, FDS_SDF);
    };

    template <>
    void DIIS<float, cpu_BLAS, double>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
        ScaleVector(0.0, FDS_SDF);
    };

#ifdef _CUDA
    template <>
    void DIIS<double, gpu_BLAS, float>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
        ScaleVector(0.0, FDS_SDF);
        q_.copy2host(*(this->blas_rt_));
    };

    template <>
    void DIIS<float, gpu_BLAS, float>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
        ScaleVector(0.0, FDS_SDF);
        q_.copy2host(*(this->blas_rt_));
    };

    template <>
    void DIIS<double, gpu_BLAS, double>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
        ScaleVector(0.0, FDS_SDF);
        q_.copy2host(*(this->blas_rt_));
    };

    template <>
    void DIIS<float, gpu_BLAS, double>::Reset()
    {
        iget_ = 0;
        iset_ = 0;
        idiff_ = 0;
        ScaleVector(0.0, FDS_SDF);
        q_.copy2host(*(this->blas_rt_));
    };

    template class DIIS<float, gpu_BLAS, float>;
    template class DIIS<double, gpu_BLAS, float>;
    template class DIIS<float, gpu_BLAS, double>;
    template class DIIS<double, gpu_BLAS, double>;
#endif

    template class DIIS<float, cpu_BLAS, float>;
    template class DIIS<double, cpu_BLAS, float>;
    template class DIIS<float, cpu_BLAS, double>;
    template class DIIS<double, cpu_BLAS, double>;
}
