#include "mixers.h"
#include "mixer.hpp"
#include "DIIS/diis.hpp"
#include "Broyden/broyden.hpp"

namespace Mixers
{
    Mixer *SetupBroyden(const int ndim, const int memory, const double alpha, const int nao)
    {
        return new Broyden<double, cpuBLAS::cpu_BLAS>(ndim, memory, alpha, nao);
    }

    Mixer *SetupDIIS(const int ndim, const int memory, const double alpha, const int nao, const DIISInternalPrecision prec)
    {
        Mixer * ptr;
        switch(prec)
        {
            case DIIS_FP32:
                ptr = new DIIS<float, cpuBLAS::cpu_BLAS, double>(ndim, memory, alpha, nao);
                break;
            case DIIS_FP64:
                ptr = new DIIS<double, cpuBLAS::cpu_BLAS, double>(ndim, memory, alpha, nao);
                break;
        }
        return ptr;
        
    }

    void Next(Mixer *ptr, const int iter)
    {
        ptr->Next(iter);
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

    void SetQDP(Mixer *ptr, double *fock) {
        ptr->SetQ(fock);
    }
    void SetQSP(Mixer *ptr, float *fock) {
        ptr->SetQ(fock);
    }

    void ConstructErrorDP(Mixer *ptr, double *fock, double *density, double *overlap) {
        ptr->ConstructError(fock, density, overlap);
    }
    void ConstructErrorSP(Mixer *ptr, float *fock, float *density, float *overlap) {
        ptr->ConstructError(fock, density, overlap);
    }

    void SetErrorDP(Mixer *ptr, double *error, const int xerr, const int yerr) {
        ptr->SetError(error, xerr, yerr);
    }
    void SetErrorSP(Mixer *ptr, float *error, const int xerr, const int yerr) {
        ptr->SetError(error, xerr, yerr);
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