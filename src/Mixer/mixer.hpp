/** \file    mixer.h *
 *
 * \brief   Electronic mixer
 *
 * \details Standard class for electronic mixers in tblite
 *
 * \author  Mark Heezen & Pit Steinbach
 *
 * \date    14/09/2024
 *
 */

#ifndef MIXER_H
#define MIXER_H
#include "lahva_wrap.hpp"
#pragma warning(disable:654)
#include "../utils/context.hpp"
namespace Mixers
{
    class Mixer
    {
    public:
        Mixer();
        virtual ~Mixer() {};

        ContextType *ctx;
        
        virtual void Next(ContextType* ctx, const int iter, const double *density) {};
        virtual void Next(ContextType* ctx, const int iter, const float *density) {};
        
        virtual float Error(ContextType* ctx, float dummy, int iter) {return (float)-1.0;};
        virtual double Error(ContextType* ctx, double dummy, int iter) {return (double)-1.0;};

        virtual void GetData(ContextType* ctx, double* qvec, const int size) {};
        virtual void GetData(ContextType* ctx, float* qvec, const int size) {};

        virtual void SetData(ContextType* ctx, const double* qvec, const int size) {};
        virtual void SetData(ContextType* ctx, const float* qvec, const int size) {};

        virtual void DiffData(ContextType* ctx, const double* qvec, const int size) {};
        virtual void DiffData(ContextType* ctx, const float* qvec, const int size) {};

        virtual void SetOverlap(ContextType* ctx, const double *overlap) {};
        virtual void SetOverlap(ContextType* ctx, const float *overlap) {};

        virtual void GetTimings(ContextType* ctx) {};
    };
};

#endif // MIXER_H