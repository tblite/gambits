#include "purification.h"
#include "tcgmblas_wrap.hpp"
#include "purifier_class.hpp"
#include <vector>
#include <iostream>
#include <string>
#include <utility>
namespace Purification
{   
    bool print = false;

    // this allocates the memory for the intermediates.
    // If done on the GPU, these only "live" there and only P makes it back to the host
    DensityPurifier::DensityPurifier(const size_t ndimINP, double* PINP,
                                     const int ipuriINP, const int precINP,
                                     const int dogpuINP, const int ioINP) : 
                                     P_fp64_{Shape(ndimINP, ndimINP),PINP,false},
                                     dogpu_{dogpuINP}, purification_type_{ipuriINP},
                                     cudart_{sizeof(double) * (4 * n2_ + 512) + 10 * (1 << 20)}
    {
        // transfer inputs
        precision_ = precINP;
        io_density_ = ioINP;

        n_ = ndimINP;
        
        // we are in the double precision constructor, make sure io_density_ is set appropriately
        if (io_density_ == PURIFICATION_IO_HOST_FP32)
        {
            io_density_ = PURIFICATION_IO_HOST_FP64;
        }
        if (io_density_ == PURIFICATION_IO_DEVICE_FP32)
        {
            io_density_ = PURIFICATION_IO_DEVICE_FP64;
        }

        // sanity checks: if we pass in a device pointer, but do not run on GPU, exit here
        if ((io_density_ == PURIFICATION_IO_DEVICE_FP64) && (dogpu_ != PURIFICATION_RUN_GPU))
        {
            // DIE("Purification must be run on GPU, if the density is passed on device.\n");
        }

        n2_ = n_ * n_;
        // initialize

        // which GPUs is used?

        if (dogpu_ == PURIFICATION_RUN_DEFAULT || dogpu_ == PURIFICATION_RUN_GPU)
        {
            // determine on which GPU we are calculating on (look for first one with enough memory)
            // check how much we need
            // memory in Bytes + 10MB buffer
            //size_t RequestedGPUmemory = sizeof(double) * (4 * n2_ + 512) + 10 * (1 << 20);
            // set to use GPUs
            dogpu_ = PURIFICATION_RUN_GPU;
            // find GPU with most available memory
           // cudart_ = std::move(CudaRuntime(RequestedGPUmemory));
            // if this fails, switch to CPU
            if (cudart_.device_id() < 0)
            {
                dogpu_ = PURIFICATION_RUN_CPU;
            }
            printf("GPU ID: %i",cudart_.device_id());
            
            gridSize_ = cudart_.gridSize(n_, 2);
        }


        // ToDo maybe we need a move here instead
        ////// ---- allocate necessary memory ---- /////

        // double precision run mode(s)
        if (precision_ == PURIFICATION_PRECISION_FP64 || precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
        {

            P2_fp64_ = Matrix<double>(P_fp64_.shape());

            // extra intermediates for TRS4
            if (purification_type_ == PURIFICATION_TYPE_TRS4)
            {
                P3_fp64_ = Matrix<double>(P_fp64_.shape());
                P4_fp64_ = Matrix<double>(P_fp64_.shape());
            } // endif TRS4 alloc
            // run on GPU, allocate memory
            if (dogpu_ == PURIFICATION_RUN_GPU)
            {

                // allocate memory on device
                if (io_density_ == PURIFICATION_IO_HOST_FP64)
                {
                    P_fp64_.copy2device(cudart_);
                }
                P2_fp64_.copy2device(cudart_);
                printf("Transfer done at this point.");
                if (purification_type_ == PURIFICATION_TYPE_TRS4)
                {
                    P3_fp64_.copy2device(cudart_);
                    P4_fp64_.copy2device(cudart_);
                }

                // allocate storage for quadratic polynomial
            } // endif GPU Purification Alloc

        } // endif double precision

        // single precision (and mixed precision) run
        if (precision_ == PURIFICATION_PRECISION_FP32 || precision_ == PURIFICATION_PRECISION_MIXED)
        {
            P_fp32_ = Matrix<float>(P_fp64_.shape(),0.0);
            if (io_density_ == PURIFICATION_IO_HOST_FP64)
            {
                // allocate host memory (needed for CPU and GPU version)
                
                for (size_t i = 0; i < n2_; i++)
                {

                    P_fp32_.data()[i] = (float)P_fp64_.data()[i];
                }
            }
            if (precision_ == PURIFICATION_PRECISION_MIXED)
            {
                // mixed precision, zero diagonal before copying over
                for (size_t i = 0; i < n_; i++)
                {
                    P_fp32_(i, i) = 0.0f;
                }
            }
            P2_fp32_ = Matrix<float>(P_fp32_.shape());

            // extra intermediates for TRS4
            if (purification_type_ == PURIFICATION_TYPE_TRS4)
            {
                P3_fp32_ = Matrix<float>(P_fp32_.shape());
                P4_fp32_ = Matrix<float>(P_fp32_.shape());
            } // endif TRS4 alloc
            // run on host
            if (dogpu_ == PURIFICATION_RUN_GPU)
            {
                P_fp32_.copy2device(cudart_);
                // single precision intermediates on CPU
                P2_fp32_.copy2device(cudart_);
                if (purification_type_ == PURIFICATION_TYPE_TRS4)
                {
                    P3_fp32_.copy2device(cudart_);
                    P4_fp32_.copy2device(cudart_);
                }
            } // endif run on cpu
        }     // endif SP

        // extras for mixed precision run
        if (precision_ == PURIFICATION_PRECISION_MIXED)
        {
            // the diagonals

            Pdiag_fp64_ = P_fp64_.get_diagonal();

            P2diag_fp64_ = Vector<double>(n_);
            printf("Size here: %i %i",Pdiag_fp64_.size(),P2diag_fp64_.size());
            if (purification_type_ == PURIFICATION_TYPE_TRS4)
            {
                P3diag_fp64_ = Vector<double>(n_);
                P4diag_fp64_ = Vector<double>(n_);
            }

            // GPU variant
            if (dogpu_ == PURIFICATION_RUN_GPU)
            {
                Pdiag_fp64_.copy2device(cudart_);
                P2diag_fp64_.copy2device(cudart_);
                if (purification_type_ == PURIFICATION_TYPE_TRS4)
                {
                    P3diag_fp64_.copy2device(cudart_);
                    P4diag_fp64_.copy2device(cudart_);
                }
            }

        } // endif mixed precision extras

    }

    //// ShutDown routine - retrieves the density matrix from GPU (if dogpu>0) & frees memory
    DensityPurifier::~DensityPurifier()
    {
        printf("Deconstructor is called. \n");
        // deallocate necessary memory
        // double precision
        if (precision_ == PURIFICATION_PRECISION_FP64 || precision_ == PURIFICATION_PRECISION_APPROX_FP64_ON2)
        {
            // ran on GPU, deallocate memory
            P_fp64_.copy2host(cudart_);
        } // endif double precision

        // single (and mixed) precision run
        if (precision_ == PURIFICATION_PRECISION_FP32 || precision_ == PURIFICATION_PRECISION_MIXED)
        {

            if (dogpu_ == PURIFICATION_RUN_GPU)
            {
                // copy to host and deallocate memory on device
                if (io_density_ == PURIFICATION_IO_HOST_FP32)
                {
                    P_fp32_.copy2host(cudart_);
                    P_fp32_.symmetrize();
                }
            } // endif GPU Purification

            // cast
            if (io_density_ == PURIFICATION_IO_DEVICE_FP64 || io_density_ == PURIFICATION_IO_HOST_FP64)
            {
                // cast to double precision (P only, not intermediates)
                Fp32toFp64(false); // this resets precision_, hence the use of adddiag
            }

            // for mixed precision case, set diagonal
            if (precision_ == PURIFICATION_PRECISION_MIXED) // copy the missing diagonals in mixed precision
            {
                if (dogpu_ == PURIFICATION_RUN_GPU)
                {
                    Pdiag_fp64_.copy2host(cudart_);
                }
            }

        } // endif SP (and mixed)
    }

    //// purifies the density
    int DensityPurifier::Purify(const double ElNum, const double thre_idempotency, const size_t maxit)
    {
        int nmatmul = 0;

        switch (dogpu_)
        {
        case (PURIFICATION_RUN_CPU):
            printf("| Purification run on CPU ");
            break;
        case (PURIFICATION_RUN_GPU):
            printf("| Purification run on GPU ");
            break;
        }

        switch (precision_)
        {
        case (PURIFICATION_PRECISION_FP32):
            printf("(single precision) ");
            break;
        case (PURIFICATION_PRECISION_FP64):
            printf("(double precision) ");
            break;
        case (PURIFICATION_PRECISION_MIXED):
            printf("(mixed precision) ");
            break;
        case (PURIFICATION_PRECISION_APPROX_FP64_ON2):
            printf("(approximate double precision with O(N^2) scaling) ");
            break;
        }

        switch (purification_type_)
        {
        case (PURIFICATION_TYPE_TRS4): // default TRS4
            printf(" using TRS4 purification.\n");
            nmatmul = this->PurifyTrs4(ElNum, thre_idempotency, maxit);
            break;
        case (PURIFICATION_TYPE_TC2): // default TC2
            printf(" using TC2 purification.\n");
            nmatmul = this->PurifyTc2(ElNum, thre_idempotency, maxit);
            break;
        }

        P_fp64_.print();

        if (print) 
        {
        std::cout << "Timing Details:" << std::endl;
        std::vector<std::string> strings({"PP computation", "P^3 calculation", "P4 computation","Raise Occupancy","Lower Occupancy","Casting from FP32 to FP64","MixedStep TRS4"});
        for (auto str : strings)
        {
            float t = timer_.get(str);
            std::cout << str << ":\t" << std::to_string(t) << std::endl;
        }
        }

        if ((nmatmul) < maxit)
        {
            printf("| Density matrix purification finished after a total of %d matrix multiplies\n", nmatmul);
        }
        else
        {
            printf("| Density matrix not purified within a total of %d matrix multiplies\n", maxit);
        }

        return nmatmul;
    }

}