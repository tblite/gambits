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
namespace Mixers
{
    class Mixer
    {
    public:
        Mixer();
        virtual ~Mixer() {};
        
        virtual void Next(const int iter, const double *density) {};
        virtual void Next(const int iter, const float *density) {};
        
        virtual float Error(float dummy, int iter) {return (float)-1.0;};
        virtual double Error(double dummy, int iter) {return (double)-1.0;};

        virtual void GetData(double* qvec, const int size) {};
        virtual void GetData(float* qvec, const int size) {};

        virtual void SetData(const double* qvec, const int size) {};
        virtual void SetData(const float* qvec, const int size) {};

        virtual void DiffData(const double* qvec, const int size) {};
        virtual void DiffData(const float* qvec, const int size) {};

        virtual void SetQ(const double* qvec, const int size) {};
        virtual void SetQ(const float* qvec, const int size) {};

        virtual void SetOverlap(const double *overlap) {};
        virtual void SetOverlap(const float *overlap) {};

    };
};

#endif // MIXER_H