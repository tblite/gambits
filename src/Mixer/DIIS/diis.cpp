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
    {
    }

    template <typename T, typename blas_impl, typename io_prec>
    DIIS<T, blas_impl, io_prec>::~DIIS()
    {
    }

    template <typename T, typename blas_impl, typename io_prec>
    void DIIS<T, blas_impl, io_prec>::SetData(ContextType* ctx, const io_prec *q, const int size)
    {
        this->timer_->push("Set data");
        if (first_ == true)
        {
            cpuBLAS::CopyVectors(size, q, Fock1_.data());
            this->UpdateGPUBuffer(Fock1_);
            first_ = false;
        }
        else
        {
            cpuBLAS::CopyVectors(size, q, Fock_.data());
            cpuBLAS::CopyVectors(size, q, this->q_.data());
            this->UpdateGPUBuffer(Fock_);
        }
        this->timer_->pop(); // Set data
    }

    template <typename T, typename blas_impl, typename io_prec>
    void DIIS<T, blas_impl, io_prec>::SetOverlap(ContextType* ctx, const io_prec *overlap)
    {
        cpuBLAS::CopyVectors(Overlap_.size(), overlap, Overlap_.data());
        this->UpdateGPUBuffer(Overlap_);
    }

    template <typename T, typename blas_impl, typename io_prec>
    void DIIS<T, blas_impl, io_prec>::ConstructError()
    {

        this->timer_->push("FDS-SDF");

        MatrixMatrixProduct(*(this->blas_rt_), Fock_, Density_, temp_, 1, 0, "N", "N");
        MatrixMatrixProduct(*(this->blas_rt_), temp_, Overlap_, temp2_, 1, 0, "N", "N");
        AddMatrices(*(this->blas_rt_), temp2_, temp2_, Error_, (T)1.0, (T)-1.0, "N", "T");
        this->Copy2host(Error_);

        this->timer_->pop(); // FDS-SDF
    }

    template <typename T, typename blas_impl, typename io_prec>
    void DIIS<T, blas_impl, io_prec>::Next(ContextType* ctx, int iter, const io_prec *density)
    {
        const int itn = iter - 1;

        this->timer_->push("Set data");
        CopyVectors(nao_ * nao_, density, Density_.data());
        this->UpdateGPUBuffer(Density_);
        this->timer_->pop(); // Set data
        ConstructError();

        // Check if the error vectors are too similar which could lead to convergence issues
        this->timer_->push("Similarity");
        if (iter > 2)
        {
            dependency_ = false;
            for (dependency_place_ = 0; dependency_place_ < dim_ - 1; dependency_place_++)
            {
                ScaleVector(0.0, temp_);
                AddMatrices(*(this->blas_rt_), E_[dependency_place_], Error_, temp_, (T)1.0, (T)-1.0, "N", "N");
                this->Copy2host(temp_);

                if (fabs(temp_.data()[IndexMaxFromVector(temp_)]) < 1.0e-10)
                {
                    dependency_ = true;
                    simcount_ = simcount_ + 1;
                    break;
                }
            }
        }
        this->timer_->pop(); // Similarity

        dim_ = std::min(memory_, itn - simcount_) + 1;

        // B matrix
        this->timer_->push("B matrix");
        if (dependency_ == true)
        {
            it1_ = dependency_place_;
            Q_[it1_] = this->q_;
            CopyVectors(Error_, E_[it1_]);

            B_(it1_ + 1, 0) = -1.0;
#pragma omp parallel for
            for (int i = 2; i < dim_; i++)
            {
                for (int j = 2; j < dim_; j++)
                {
                    B_(i, j) = cpu::FrobeniusInnerProduct(E_[i - 1], E_[j - 1]);
                }
            }
        }
        else
        {
            it1_ = (itn - simcount_ - 1) % memory_;
            Q_[it1_] = this->q_;
            CopyVectors(Error_, E_[it1_]);
            
            B_(it1_ + 1, 0) = -1.0;

#pragma omp parallel for
            for (int j = 1; j < dim_; j++)
            {
                B_(it1_ + 1, j) = cpu::FrobeniusInnerProduct(E_[it1_], E_[j - 1]);
            }
        }
        this->timer_->pop(); // Construct B matrix

        // Damping
        if (iter == 2)
        {
            this->timer_->push("Damping");
            ScaleVector(*(this->blas_rt_), alpha_, this->q_);
            AddVectors(*(this->blas_rt_), 1 - alpha_, Fock1_, this->q_);
            this->timer_->pop(); // Damping

            Reset();
            return;
        }

        // Construct solution vector
        cpu::ScaleVector(0.0, c_);
        c_(0, 0) = -1;

        // Solve system of equations
        this->timer_->push("Solve");
        if (itn - simcount_ < memory_)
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
        this->timer_->pop(); // Solve

        // Calculate new Fock matrix
        this->timer_->push("New Fock");
        ScaleVector(*(this->blas_rt_), 0, this->q_);
        for (int i = 1; i < dim_; i++)
        {
            AddVectors(*(this->blas_rt_), static_cast<T>(c_(i, 0)), Q_[i - 1], this->q_);
        }
        this->timer_->pop(); // New Fock

        Reset();
    }

    template <typename T, typename blas_impl, typename io_prec>
    void DIIS<T, blas_impl, io_prec>::Reset()
    {
        this->iget_ = 0;
        this->iset_ = 0;
        this->idiff_ = 0;
        ScaleVector(0.0, Error_);
        this->Copy2host(this->q_);
    }

    template <typename T, typename blas_impl, typename io_prec>
    io_prec DIIS<T, blas_impl, io_prec>::Error(ContextType* ctx, io_prec dummy, const int iter)
    {
        this->timer_->push("Error calc");
        T error;
        
        if (iter == 1)
        {
            error = FrobeniusNorm(*(this->blas_rt_), this->dq_) * std::sqrt(1.0 / ndim_);
        }
        else 
        {
            int index;
            index = IndexMaxFromVector(E_[it1_]);
            error = E_[it1_].data()[index];
        }

        this->timer_->pop(); // Error calc
        return error;
    }

#ifdef _CUDA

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
