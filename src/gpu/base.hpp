#ifndef TC_PURIFICATION_GPUCLASS_BASE_HPP
#define TC_PURIFICATION_GPUCLASS_BASE_HPP

#include "purification.h"
#include "../base.hpp"

namespace Purification
{
  
  class DensityPurifierGPUBase : public DensityPurifierBase
  {
    protected:
      CudaRuntime cudart_;
       // used to collect the trace on GPU
      Matrix<double> tmp_;
      int gridSize_;
      // routines to keep track if polynomials or gamma has been computed in the current iteration already
      // this is intended to improve efficiency (avoid matrix multiplies) 

      // cublas symm stuff - we need symm for stability reasons
      cublasSideMode_t  lcu_ = CUBLAS_SIDE_LEFT, rcu_ = CUBLAS_SIDE_RIGHT;
      cublasFillMode_t  upcu_ = CUBLAS_FILL_MODE_UPPER ,locu_ = CUBLAS_FILL_MODE_LOWER;


    protected:
      /////////////////////////////////////////////////
      /// \fn double GetTraceP(); 
      /// \brief Get trace of current P
      /////////////////////////////////////////////////
      virtual double GetTraceP() = 0;              

      /////////////////////////////////////////////////
      /// \fn double GetPP();
      /// \brief compute P*P and return trace
      /////////////////////////////////////////////////
      virtual double GetPP() = 0;                  // compute P*P     (+trace)

      /////////////////////////////////////////////////
      /// \fn double GetP3();
      /// \brief compute P*P*P and return trace
      /// \details forces GetPP(), if P*P is not available
      /////////////////////////////////////////////////
      virtual double GetP3() = 0;                  // compute P*P*P   (+trace)

      /////////////////////////////////////////////////
      /// \fn double GetP4();
      /// \brief compute P*P*P*P and return trace     
      /// \details forces GetPP(), if P*P is not available
      /////////////////////////////////////////////////
      virtual double GetP4() = 0;                  // compute P*P*P*P (+trace)

      // update routines (return the trace)
      /////////////////////////////////////////////////
      /// \fn RaiseOccup2()
      /// \brief updates P (raising occupation) and returns new traceP
      /// \details update as: P=2P-P*P, performs no matrix multiply (uses stored matrices)
      /////////////////////////////////////////////////
      virtual double RaiseOccup2() = 0;

      /////////////////////////////////////////////////
      /// \fn LowerOccup2()
      /// \brief updates P (lowering occupation) and returns new traceP
      /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
      /////////////////////////////////////////////////
      virtual double LowerOccup2() = 0;

      /////////////////////////////////////////////////
      /// \fn MixedStepTRS4()
      /// \brief updates P (exactly setting occupation) and returns new traceP
      /// \details update as: P=F+gamma*G, performs no matrix multiply (uses stored matrices)
      /////////////////////////////////////////////////
      double MixedStepTRS4() = 0;

      /////////////////////////////////////////////////
      /// \fn MwWeeneyUpdate()
      /// \brief updates P and returns new traceP
      /// \details update as: 3P^2 - 2P^3 
      /////////////////////////////////////////////////
      virtual double McWeeneyUpdate(const double) = 0 ;


    public:
      // constructors
      // density matrix can be passed in as host memory or device memory
      /////////////////////////////////////////////////
      /// \fn DensityPurifier *DensityPurifier(const size_t,double*,const int ipuri=PURIFICATION_TYPE_TC2,
      ///              const int prec=PURIFICATION_PRECISION_FP64, 
      ///              const int dogpu=PURIFICATION_RUN_DEFAULT,
      ///              const int io=PURIFICATION_IO_HOST_FP64);
      /// \brief constructor for purification code
      /// 
      /// \param[in] nmo      : number of orbitals
      /// \param[in,out] dens : pointer to density matrix (will be purified)
      /// \param[in] prec     : precision to be used 
      /// \param[in] dogpu    : use  GPU or not
      /// \param[in] io       : where is the density come from (is memory on host or on device?)
      /////////////////////////////////////////////////
      DensityPurifierGPUBase(const size_t ndim, int nP) :  DensityPurifierBase{ndim, nP}, cudart_{ndim,6}, tmp_(Shape(ndim, ndim)) {};
      virtual ~DensityPurifierGPUBase() 
      {
        cudaError_t istat = cudaGetLastError();
        get_cuda_error(istat);
        delete timer_;
        delete ctx;
      };

      virtual void SetDensity(Matrix<double>& Dens) = 0;

      virtual void GetDensity(Matrix<double>& Dens) = 0;

      virtual void TransformAO2MO(Matrix<double>& F) override;

      virtual void TransformMO2AO(Matrix<double>& Dens) override;

      virtual void GetBoundsGershgorin(Matrix<double>& Fock, double& cpot, double& hmax, double& hmin) override;

      virtual void GetDensityGuess(const double EFermi, const double Fmax, const double Fmin, const double elnum, Matrix<double>& Fock, Matrix<double>& Dens) override;
  };

}
#endif