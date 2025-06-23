/** \file    mixers.h *
 *
 * \brief   Electronic mixers
 *
 * \details This file contains an overview of the electronic mixer implementations
 *          in tblite.
 *
 * \author  Mark Heezen & Pit Steinbach
 *
 * \date    14/09/2024
 *
 */

#ifndef MIXERS_H
#define MIXERS_H

enum Precision
{
    FP32 = 0,
    FP64 = 1,
};

enum DIISRunmode
{
    DIIS_RUNMODE_DEFAULT = 0,
    DIIS_RUNMODE_CPU = 1,
    DIIS_RUNMODE_GPU = 2,
};

class ContextType;

namespace Mixers
{
    class Mixer;

    extern "C" Mixer *SetupBroyden(ContextType* ctx, const int ndim, const int memory, const double alpha, const int nao, const Precision prec = FP64);
    extern "C" Mixer *SetupDIIS(ContextType* ctx, const int ndim, const int memory, const double alpha, const double *overlap, const int nao, const DIISRunmode runmode = DIIS_RUNMODE_DEFAULT, const Precision io_prec = FP64, const Precision int_prec = FP32);
    extern "C" void NextDP(ContextType* ctx, Mixer *ptr, const int iter, const double *density);
    extern "C" void NextSP(ContextType* ctx, Mixer *ptr, const int iter, const float *density);
    extern "C" void Destroy(ContextType* ctx, Mixer *ptr);

    extern "C" void GetDataDP(ContextType* ctx, Mixer *ptr, double *qvec, const int size);
    extern "C" void GetDataSP(ContextType* ctx, Mixer *ptr, float *qvec, const int size);
    extern "C" void SetDataDP(ContextType* ctx, Mixer *ptr, const double *qvec, const int size);
    extern "C" void SetDataSP(ContextType* ctx, Mixer *ptr, const float *qvec, const int size);
    extern "C" void DiffDataDP(ContextType* ctx, Mixer *ptr, const double *qvec, const int size);
    extern "C" void DiffDataSP(ContextType* ctx, Mixer *ptr, const float *qvec, const int size);

    extern "C" double GetErrorDP(ContextType* ctx, Mixer *ptr, const int iter, const double dummy = 0.0);
    extern "C" float GetErrorSP(ContextType* ctx, Mixer *ptr, const int iter, const float dummy = 0.0);

    extern "C" void GetTiming(ContextType* ctx, Mixer *ptr);

} // namespace Mixer

#endif // MIXERS_H