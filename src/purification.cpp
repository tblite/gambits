/* \file    purification.cpp */
/* \brief   Class and helper functions for density matrix purification
 * \details This file contains the density matrix purification class 
 *          and helper functions (turn Fock matrix into a density matrix 
 *          guess. 
 *          It can perform the purification on the CPU and GPU (single and double precision).
 * \author  Christoph Bannwarth
 * \date    22/05/2020
 *
 */

#include "purification.h"
#include "cpu/tcgmblas_wrap.hpp"
#include "gpu/pure/purifier_gpu.hpp"
#include "cpu/pure/purifier_cpu.hpp"
#include "gpu/mixed/purifier_gpu.hpp"

#include <stdio.h>
#include <cstring>

#include <algorithm>


/// \namespace Purification 
/// \brief Purification routines
namespace Purification
{
  
  //cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc      
  //     purification wrapper: prepares initial guess for ptr, such that 
  //                           FP - PF =0 and invokes purification scheme
  //cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc     
  void PurifyFock(const size_t nmo, const  double ElNum, const double thrPP, const double* Fock, double* Dens, const int PurificationType,const int PurificationMode,const int PurificationPrecision) 
  {
    const size_t maxit=200; 
    // get guess for density by rescaling Fock spectrum using Gershgorin's disc theorem
    // get estimates 
    double EFermi,Fmax,Fmin;
    Shape smo(nmo, nmo);
    GetBoundsGershgorin(nmo,Fock,EFermi,Fmax,Fmin);//done
  
    // this will use the estimated bounds and Fermi level to obtain a non-idempotent density matrix 
    // using an approximate linear occupation function.    
    // The guess is non-idempotent, but it fulfills the necessary [F,D]=0 requirement.
    // We use the standard guess, as e.g., used by Niklasson et al. in J. Chem. Phys. 118, 8611 (2003).
    GetDensityGuess(nmo,EFermi,Fmax,Fmin,ElNum,Fock,Dens);
  
    // use a canonical purification to obtain the density matrix
    //PurifyDensity(nmo,ElNum,thrPP,maxit,Dens,PurificationType,PurificationMode,PurificationPrecision);  
  }



  
  DensityPurifierBase* PurifyFockSetup(const size_t nmo, const double thrPP, const size_t maxit, 
                      const int PurificationType, const int PurificationMode, const int PurificationPrecision, size_t printlevel)
  {
    DensityPurifierBase* ptr;
    bool trs4 = false;
    if (PurificationType == PURIFICATION_TYPE_TRS4)
      trs4 = true;
    else if (PurificationType == PURIFICATION_TYPE_TC2 )
      trs4 = false;
    else 
    {
      printf("Incorrect purification method.");
      printf("%i",PurificationType);
    }

    int igpu; 

    if (PurificationMode == PURIFICATION_RUN_DEFAULT)
    {
      if (nmo < 70)
        igpu = PURIFICATION_RUN_CPU;
      else
        igpu = PURIFICATION_RUN_GPU;
    }
    else
    igpu = PurificationMode;

    switch (igpu)
        {
        case (PURIFICATION_RUN_CPU):
            if (printlevel > 0) printf("| Purification run on CPU ");
            
        switch (PurificationPrecision)
        {
        case (PURIFICATION_PRECISION_FP32):
            if (printlevel > 0) printf("(single precision) ");
            ptr = new DensityPurifierCPU<float>(nmo, trs4);
            break;
        case (PURIFICATION_PRECISION_FP64):
            if (printlevel > 0) printf("(double precision) ");
            ptr = new DensityPurifierCPU<double>(nmo, trs4);
            break;
        case (PURIFICATION_PRECISION_MIXED):
            if (printlevel > 0) printf("(double precision) ");
            ptr = new DensityPurifierCPU<double>(nmo, trs4);
            break;
        case (PURIFICATION_PRECISION_APPROX_FP64_ON2):
            if (printlevel > 0) printf("(approximate double precision with O(N^2) scaling) ");
            ptr = new DensityPurifierCPU<double>(nmo, trs4);
            break;
        }
        break;
        case (PURIFICATION_RUN_GPU):
            if (printlevel > 0) printf("| Purification run on GPU ");
            switch (PurificationPrecision)
        {
        case (PURIFICATION_PRECISION_FP32):
            if (printlevel > 0) printf("(single precision) ");
            ptr = new DensityPurifierGPU<float>(nmo, trs4);
            break;
        case (PURIFICATION_PRECISION_FP64):
            if (printlevel > 0) printf("(double precision) ");
            ptr = new DensityPurifierGPU<double>(nmo, trs4);
            break;
        case (PURIFICATION_PRECISION_MIXED):
            if (printlevel > 0) printf("(mixed precision scheme) ");
            ptr = new DensityPurifierGPUMixed(nmo, trs4);
            break;
        }
      break;
      }
      printf("\n");
      ptr->AddEntryTimer("Create Context.");
      ptr->ctx = new Context(printlevel, maxit, thrPP);
      ptr->StopTimer();
      return ptr;
  }

  void SetTransformationMatrix(DensityPurifierBase* ptr, const double* X)
  {
    ptr->SetTransformation(X);
  }


  void GetDensityAO(DensityPurifierBase* ptr, const double* Fock, double* Dens, const double ElNum)
  {
    
    if (ptr->ctx->prlevel > 0) printf("Number of electrons: %f \n", ElNum);

    Matrix<double> D(ptr->getShape(),Dens,false);
    Matrix<double> F(ptr->getShape(),Fock);

    ptr->TransformAO2MO(F);
    
    ptr->AddEntryTimer("Gershgorin");
    double chempot, fmax, fmin;
    GetBoundsGershgorin(F, chempot, fmax, fmin);
    ptr->StopTimer();
    
    ptr->AddEntryTimer("Guess");
    GetDensityGuess(chempot, fmax, fmin, ElNum, F, D);
    ptr->StopTimer();

    ptr->SetDensity(D);
    
    int nmatmul;
    nmatmul = ptr->Purify(ElNum);
      
    if ((nmatmul) < ptr->ctx->maxiter)
        {
          if (ptr->ctx->prlevel > 0) ptr->ctx->message("| Density matrix purification finished after a total of " + std::to_string(nmatmul) +" matrix multiplies\n");
        }
        else
        {
          if (ptr->ctx->prlevel > 0) ptr->ctx->message("| Density matrix not purified within a total of %d matrix multiplies\n", ptr->ctx->maxiter);
        }

      if (ptr->ctx->prlevel > 1) ptr->printTimings();

      ptr->GetDensity(D);
      ptr->Reset();

      ptr->TransformMO2AO(D);
  }

  void GetDensityMO(DensityPurifierBase* ptr, const double* Fock, double* Dens, const double ElNum)
  {

  }

  void DeletePointer(DensityPurifierBase* ptr)
  {
    ptr->~DensityPurifierBase();
    //delete ptr;
  };
  
  //cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc      
  // This estimates the max and min eigenvalues of matrix H using 
  // Gershgorin's circle theorem 
  // additionally the estimate for the chemical potential is provided 
  // via mu=tr(H)/N
  //cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc      
  // \param[in]   n   : dimension
  // \param[in]   H   : Fock matrix
  // \param[out] cpot : chemical potential
  // \param[out] hmax : estimated maximum eigenvalue
  // \param[out] hmin : estimated minimum eigenvalue
  void GetBoundsGershgorin(const size_t n, const double* H, double& cpot, double& hmax, double& hmin)
  {
    // set initial values  to something large
    hmin=9.0e50;
    hmax=-9.0e50;
    cpot=0.0e0;

    Matrix<double> Fock(Shape(n,n),H);

    Vector<double> diag_ = Fock.get_diagonal();
    cpot = diag_.sum();

    Vector<double> off_diag_(diag_.size(), 0.0);
    // chemical potential
    for( size_t i = 0 ; i < n ; i++)
    {
      for(size_t j = 0; j < n; j++)
      {
        if (i == j)
        {
            continue;
        }
        else
        {
            off_diag_[i] += fabs(Fock(i,j));
        }
      }
    }

    cpuBLAS::AddVectors(-1.0, off_diag_, diag_);
    hmin = *std::min_element(diag_.begin(), diag_.end());

    cpuBLAS::AddVectors(2.0, off_diag_, diag_);
    hmax = *std::max_element(diag_.begin(), diag_.end());

    double nfloat=(double) n;
    cpot/=nfloat; // estimate of chemical potential
  }

  void GetBoundsGershgorin(const Matrix<double>& Fock, double& cpot, double& hmax, double& hmin)
  {
    // set initial values  to something large
    hmin=9.0e50;
    hmax=-9.0e50;
    cpot=0.0e0;

    size_t n = Fock.shape().first;

    Vector<double> diag_ = Fock.get_diagonal();
    cpot = diag_.sum();

    Vector<double> off_diag_(diag_.size(), 0.0);
    // chemical potential
    for( size_t i = 0 ; i < n ; i++)
    {
      for(size_t j = 0; j < n; j++)
      {
        if (i == j)
        {
            continue;
        }
        else
        {
            off_diag_[i] += fabs(Fock(i,j));
        }
      }
    }

    cpuBLAS::AddVectors(-1.0, off_diag_, diag_);
    hmin = *std::min_element(diag_.begin(), diag_.end());

    cpuBLAS::AddVectors(2.0, off_diag_, diag_);
    hmax = *std::max_element(diag_.begin(), diag_.end());

    double nfloat=(double) n;
    cpot/=nfloat; // estimate of chemical potential
  }

  //cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc      
  //     initial guess, such that 
  //     FP - PF =0
  //     The polynomials of ptr, which occur during purification, preserve that 
  //     property of the density matrix, while becoming more pure (or idempotent)
  //     we use the guess  from 10.1063/1.4943213
  //cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc      
  // \param[in]   nmo   : ndim
  // \param[in]  EFermi : Fermi level
  // \param[in]  Fmax   : maximum eigenvalue of F
  // \param[in]  Fmin   : minimum eigenvalue of F
  // \param[in]  Fock   : Fock matrix
  // \param[out] Dens   : density matrix guess
  void GetDensityGuess(const size_t nmo, const double EFermi, const double Fmax, const double Fmin, const double elnum, const double* Fock, double* Dens)
  {
        double nfloat=(double)  nmo; 
  // --- get rescaling factors b1 and b2
        double b1=elnum/nfloat;
        double tmp1=Fmax-EFermi;
        double tmp2=EFermi-Fmin;
        tmp1=b1/(tmp1+1.0e-12);
        tmp2=(1.0-b1)/(tmp2+1.0e-12);
        double b2=(tmp1 < tmp2) ? tmp1 : tmp2; 
        b2+=1.0e-12;
  // --- inital density matrix  -> renormed, reversed Fock matrix
  //    P0 = b1 * I + b2 * (mu * I - H )
        tmp1=b1/b2;
        // copy Fock
        cpuBLAS::CopyVectors(nmo*nmo,Fock,Dens);

        tmp1+=EFermi;
        Matrix<double> D(Shape(nmo,nmo),Dens, false);
        // now add diagonal shift term
        for(size_t i=0; i < nmo ; i++) 
        {
          D(i,i)-=tmp1;
        }
        // this is b2*(tmp1*I  + EFermi*I  -  H), with b1 = b2*tmp1 - with sign inversal;
        cpuBLAS::ScaleVector(-1.0*b2,D);
  }

    void GetDensityGuess(const double EFermi, const double Fmax, const double Fmin, const double elnum, const Matrix<double>& Fock, Matrix<double>& Dens)
  {
        double nfloat=(double)  Dens.shape().first; 
  // --- get rescaling factors b1 and b2
        double b1=elnum/nfloat;
        double tmp1=Fmax-EFermi;
        double tmp2=EFermi-Fmin;
        tmp1=b1/(tmp1+1.0e-12);
        tmp2=(1.0-b1)/(tmp2+1.0e-12);
        double b2=(tmp1 < tmp2) ? tmp1 : tmp2; 
        b2+=1.0e-12;
  // --- inital density matrix  -> renormed, reversed Fock matrix
  //    P0 = b1 * I + b2 * (mu * I - H )
        tmp1=b1/b2;
        // copy Fock
        cpuBLAS::CopyVectors(Fock,Dens);

        tmp1+=EFermi;
        
        // now add diagonal shift term
        for(size_t i=0; i < Dens.shape().first ; i++) 
        {
          Dens(i,i)-=tmp1;
        }
        // this is b2*(tmp1*I  + EFermi*I  -  H), with b1 = b2*tmp1 - with sign inversal;
        cpuBLAS::ScaleVector(-1.0*b2,Dens);
  }

  //cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc      
  //     initial guess as above, but in the AO basis, such that 
  //     FDS - SDF =0
  //     requires overlap as input and does Gershgorin estimate internally
  //     we use the guess  from 10.1063/1.4943213
  //cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc      
  // \param[in]   nao   : ndim
  // \param[in]  Fock   : Fock matrix (nonorthogonal AO basis)
  // \param[in]  Ovlp   : Overlap matrix (nonorthogonal AO basis)
  // \param[out] Dens   : density matrix guess (nonorthogonal AO basis)
  void GetDensityGuessAO(const size_t nao, const double elnum, const double* Fock, const double *Ovlp, double* Dens)
  {
    double EFermi,Fmax,Fmin;
    EFermi=Fmax=Fmin=0.0;
    GetBoundsGershgorin(nao,Fock,EFermi,Fmax,Fmin);
    const size_t n2=nao*nao;
    double nfloat=(double)  nao; 
    // --- get rescaling factors b1 and b2
    double b1=elnum/nfloat;
    double tmp1=Fmax-EFermi;
    double tmp2=EFermi-Fmin;
    tmp1=b1/(tmp1+1.0e-12);
    tmp2=(1.0-b1)/(tmp2+1.0e-12);
    double b2=(tmp1 < tmp2) ? tmp1 : tmp2; 
    b2+=1.0e-12;
    // --- inital density matrix  -> renormed, reversed Fock matrix
    //    P0 = b1 * I + b2 * (mu * I - H )
    tmp1=b1/b2;
    // copy Fock 
    cpuBLAS::CopyVectors(n2,Fock,1,Dens,1);
    tmp1+=EFermi;
    tmp1*=(-1.0);
    // now add diagonal shift term in nonorthogonal AO basis
    cpuBLAS::AddVectors(n2,tmp1,Ovlp,1,Dens,1);
    // this is b2*(tmp1*I  + EFermi*I  -  H), with b1 = b2*tmp1 - with sign inversal;
    cpuBLAS::ScaleVector(n2,-1.0*b2,Dens,1);  
  }

  
} // namespace Purification

