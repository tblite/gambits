/** \file    mixer.h *
 *
 * \brief   Electronic mixer
 *
 * \details Standard class for electronic mixers in tblite
 *
 * \author  Mark Heezen & Pit Steinbach
 *
 * \date    09/09/2024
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
        virtual void GetData(Vector<double>& qvec) {};
        virtual void SetData(Vector<double>& qvec) {};
        virtual void DiffData(Vector<double>& qvec) {};
        
        virtual void GetData(Vector<float>& qvec) {};
        virtual void SetData(Vector<float>& qvec) {};
        virtual void DiffData(Vector<float>& qvec) {};

        virtual void SetFDS(const int iter, const double *fock, const double *density, const double *overlap) {};
        virtual void SetFDS(const int iter, const float *fock, const float *density, const float *overlap) {};

        virtual void CalcError() {};
    };
};

#endif // MIXER_H