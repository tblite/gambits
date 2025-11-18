#include "mixers.h"
#include "mixer.hpp"
#include "DIIS/diis.hpp"
#include "Broyden/broyden.hpp"

namespace Mixers
{
    Mixer *SetupBroyden(ContextType* ctx, const int ndim, const int memory, const double alpha, const int nao, const Precision prec)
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

    Mixer *SetupDIIS(ContextType* ctx, const int ndim, const int memory, const double alpha, const double *overlap, const int nao, DIISRunmode runmode, const Precision io_prec, Precision int_prec)
    {

        Mixer * ptr = nullptr;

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
            ctx->error("This GAMBITS build does not support GPU acceleration. Rebuild from source with gpu support.");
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
        if (ptr == nullptr)
        {
            ctx->error("Failed to create DIIS mixer with the given precision settings.");
            return nullptr;
        }
        ptr->SetOverlap(ctx, overlap);

        return ptr;
    }

    void NextDP(ContextType* ctx, Mixer *ptr, const int iter, const double *density)
    {
        ptr->Next(ctx, iter, density);
    }

    void NextSP(ContextType* ctx, Mixer *ptr, const int iter, const float *density)
    {
        ptr->Next(ctx, iter, density);
    }

    void Destroy(ContextType* ctx, Mixer *ptr)
    {
        delete ptr;
    }

    void GetDataDP(ContextType* ctx, Mixer *ptr, double *qvec, const int size)
    {   
        ptr->GetData(ctx, qvec, size);
    }
    void GetDataSP(ContextType* ctx, Mixer *ptr, float *qvec, const int size)
    {   
        ptr->GetData(ctx, qvec, size);
    }

    void SetDataDP(ContextType* ctx, Mixer *ptr, const double *qvec, const int size)
    {
        ptr->SetData(ctx, qvec, size);
    }
    void SetDataSP(ContextType* ctx, Mixer *ptr, const float *qvec, const int size)
    {
        ptr->SetData(ctx, qvec, size);
    }

    void DiffDataDP(ContextType* ctx, Mixer *ptr, const double *qvec, const int size)
    {   
        ptr->DiffData(ctx, qvec, size);
    }
    void DiffDataSP(ContextType* ctx, Mixer *ptr, const float *qvec, const int size)
    {   
        ptr->DiffData(ctx, qvec, size);
    }

    double GetErrorDP(ContextType* ctx, Mixer *ptr, const int iter, const double dummy)
    {        
        return ptr->Error(ctx, dummy, iter);
    }
    float GetErrorSP(ContextType* ctx, Mixer *ptr, const int iter, const float dummy)
    {
        return ptr->Error(ctx, dummy, iter);
    }

    void GetTiming(ContextType* ctx, Mixer *ptr)
    {
        ptr->GetTimings(ctx);
    }
    
}