/** \file    mixers.h *
 *
 * \brief   Electronic mixers
 *
 * \details This file contains an overview of the electronic mixer implementations
 *          in tblite.
 *
 * \author  Mark Heezen & Pit Steinbach
 *
 * \date    09/09/2024
 *
 */

#ifndef MIXERS_H
#define MIXERS_H

enum DIISInternalPrecision
{
    DIIS_FP32 = 0,
    DIIS_FP64 = 1,
};

namespace Mixers
{
    class Mixer;

    extern "C" Mixer *SetupBroyden(const int ndim, const int memory, const double alpha, const int nao);
    extern "C" Mixer *SetupDIIS(const int ndim, const int memory, const double alpha, const int nao, const DIISInternalPrecision prec = DIIS_FP32);
    extern "C" void GetData(Mixer *ptr, double *qvec, const int size);
    extern "C" void GetDataSP(Mixer *ptr, float *qvec, const int size);
    extern "C" void SetData(Mixer *ptr, const double *qvec, const int size);
    extern "C" void SetDataSP(Mixer *ptr, const float *qvec, const int size);
    extern "C" void DiffData(Mixer *ptr, const double *qvec, const int size);
    extern "C" void DiffDataSP(Mixer *ptr, const float *qvec, const int size);
    extern "C" void Next(Mixer *ptr, const int iter);
    extern "C" float GetErrorSP(Mixer *ptr, const int iter, const float dummy = 0.0);
    extern "C" double GetErrorDP(Mixer *ptr, const int iter, const double dummy = 0.0);
    extern "C" void Destroy(Mixer *ptr);
    extern "C" void SetFDS(Mixer *ptr, int iter, const double *fock, const double *density, const double *overlap);
    extern "C" void SetFDSSP(Mixer *ptr, int iter, const float *fock, const float *density, const float *overlap);
    extern "C" void CalcError(Mixer *ptr);

} // namespace Mixer

#endif // MIXERS_H