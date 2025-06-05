#include "mixers.h"
#include "mixer.hpp"
#include "DIIS/diis.hpp"
#include "Broyden/broyden.hpp"

namespace Mixers
{
    Mixer *SetupBroyden(const int ndim, const int memory, const double alpha, const int nao, const Precision prec)
    {
        Mixer * ptr;
        switch(prec)
        {
            case FP32:
                ptr = new Broyden<float, cpuBLAS::cpu_BLAS>(ndim, memory, alpha, nao);
            break;
            case FP64:
                return new Broyden<double, cpuBLAS::cpu_BLAS>(ndim, memory, alpha, nao);
        }

        return ptr;
    }

    Mixer *SetupDIIS(const int ndim, const int memory, const double alpha, const double *overlap, const int nao, DIISRunmode runmode, const Precision io_prec, Precision int_prec)
    {

        Mixer * ptr;

        if (runmode == DIIS_RUNMODE_DEFAULT)
        {
            if (nao > 2500)
                #ifdef _CUDA
                    runmode = DIIS_RUNMODE_GPU;
                #else
                    runmode = DIIS_RUNMODE_CPU;
                #endif
            else
                runmode = DIIS_RUNMODE_CPU;
        }
        #ifndef _CUDA
        else if (runmode == DIIS_RUNMODE_GPU)
        {

            std::cout << "DIIS GPU mode is not supported in this build. Please compile with CUDA support to use GPU. For now, using CPU." << std::endl;
            runmode = DIIS_RUNMODE_CPU;
        }
        #endif

        switch(runmode)
        {
            case DIIS_RUNMODE_CPU:
                if (int_prec == FP32 && io_prec == FP64)
                    ptr = new DIIS<float, cpuBLAS::cpu_BLAS, double>(ndim, memory, alpha, nao);
                else if (int_prec == FP32 && io_prec == FP32)
                    ptr = new DIIS<float, cpuBLAS::cpu_BLAS, float>(ndim, memory, alpha, nao);
                else if (int_prec == FP64 && io_prec == FP64)
                    ptr = new DIIS<double, cpuBLAS::cpu_BLAS, double>(ndim, memory, alpha, nao);
                else if (int_prec == FP64 && io_prec == FP32)
                    ptr = new DIIS<double, cpuBLAS::cpu_BLAS, float>(ndim, memory, alpha, nao);
            break;

            #ifdef _CUDA
                case DIIS_RUNMODE_GPU:
                    if (int_prec == FP32 && io_prec == FP64)
                        ptr = new DIIS<float, gpuBLAS::gpu_BLAS, double>(ndim, memory, alpha, nao);
                    else if (int_prec == FP32 && io_prec == FP32)
                        ptr = new DIIS<float, gpuBLAS::gpu_BLAS, float>(ndim, memory, alpha, nao);
                    else if (int_prec == FP64 && io_prec == FP64)
                        ptr = new DIIS<double, gpuBLAS::gpu_BLAS, double>(ndim, memory, alpha, nao);
                    else if (int_prec == FP64 && io_prec == FP32)
                        ptr = new DIIS<double, gpuBLAS::gpu_BLAS, float>(ndim, memory, alpha, nao);
                    break;
            #endif

        }

        ptr->SetOverlap(overlap);

        return ptr;
    }

    void NextDP(Mixer *ptr, const int iter, const double *density)
    {
        ptr->Next(iter, density);
    }

    void NextSP(Mixer *ptr, const int iter, const float *density)
    {
        ptr->Next(iter, density);
    }

    void Destroy(Mixer *ptr)
    {
        delete ptr;
    }

    void GetDataDP(Mixer *ptr, double *qvec, const int size)
    {   
        ptr->GetData(qvec, size);
    }
    void GetDataSP(Mixer *ptr, float *qvec, const int size)
    {   
        ptr->GetData(qvec, size);
    }

    void SetDataDP(Mixer *ptr, const double *qvec, const int size)
    {
        ptr->SetData(qvec, size);
    }
    void SetDataSP(Mixer *ptr, const float *qvec, const int size)
    {
        ptr->SetData(qvec, size);
    }

    void DiffDataDP(Mixer *ptr, const double *qvec, const int size)
    {   
        ptr->DiffData(qvec, size);
    }
    void DiffDataSP(Mixer *ptr, const float *qvec, const int size)
    {   
        ptr->DiffData(qvec, size);
    }

    double GetErrorDP(Mixer *ptr, const int iter, const double dummy)
    {        
        return ptr->Error(dummy, iter);
    }
    float GetErrorSP(Mixer *ptr, const int iter, const float dummy)
    {
        return ptr->Error(dummy, iter);
    }

}