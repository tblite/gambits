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

    void GetData(Mixer *ptr, double *qvec, const int size)
    {   
        Vector<double> QVEC(size, qvec, false);
        ptr->GetData(QVEC);
    }

    void SetData(Mixer *ptr, const double *qvec, const int size)
    {
        Vector<double> QVEC(size, qvec);
        ptr->SetData(QVEC);
    }

    void DiffData(Mixer *ptr, const double *qvec, const int size)
    {   
        Vector<double> QVEC(size, qvec);
        ptr->DiffData(QVEC);
    }


    void GetDataSP(Mixer *ptr, float *qvec, const int size)
    {   
        Vector<float> QVEC(size, qvec, false);
        ptr->GetData(QVEC);
    }

    void SetDataSP(Mixer *ptr, const float *qvec, const int size)
    {
        Vector<float> QVEC(size, qvec);
        ptr->SetData(QVEC);
    }

    void DiffDataSP(Mixer *ptr, const float *qvec, const int size)
    {   
        Vector<float> QVEC(size, qvec);
        ptr->DiffData(QVEC);
    }

    void SetFDS(Mixer *ptr, const int iter, const double *fock, const double *density, const double *overlap) {
        ptr->SetFDS(iter, fock, density, overlap);
    }

    void SetFDSSP(Mixer *ptr, const int iter, const float *fock, const float *density, const float *overlap) {
        ptr->SetFDS(iter, fock, density, overlap);
    }

    void CalcError(Mixer *ptr) {
        ptr->CalcError();
    }

    void Next(Mixer *ptr, int iter)
    {
        ptr->Next(iter);
    }

    float GetErrorSP(Mixer *ptr, const int iter, const float dummy)
    {
        return ptr->Error(dummy, iter);
    }

    double GetErrorDP(Mixer *ptr, const int iter, const double dummy)
    {        
        return ptr->Error(dummy, iter);
    }

    void Destroy(Mixer *ptr)
    {
        delete ptr;
    }
}