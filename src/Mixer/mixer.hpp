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
#include "tcgmblas_wrap.hpp"
#pragma warning(disable:654)
namespace Mixers
{
    class Mixer
    {
    public:
        Mixer();
        virtual ~Mixer() {};
        virtual void Next(const int iter) = 0;
        virtual float Error(float dummy, int iter) {return (float)-1.0;};
        virtual double Error(double dummy, int iter) {return (double)-1.0;};
        virtual void GetData(double* qvec, const int size) {};
        virtual void SetData(const double* qvec, const int size) {};
        virtual void DiffData(const double* qvec, const int size) {};
        
        virtual void GetData(float* qvec, const int size) {};
        virtual void SetData(const float* qvec, const int size) {};
        virtual void DiffData(const float* qvec, const int size) {};

        virtual void SetQ(double *fock) {};
        virtual void SetQ(float *fock) {};
        
        virtual void ConstructError(double *fock, double *density, double *overlap) {};
        virtual void ConstructError(float *fock, float *density, float *overlap) {};
        virtual void SetError(double *error, const int xerr, const int yerr) {};
        virtual void SetError(float *error, const int xerr, const int yerr) {};

    };
};

#endif // MIXER_H