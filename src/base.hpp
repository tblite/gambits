#ifndef TC_PURIFICATION_BASECLASS_HPP
#define TC_PURIFICATION_BASECLASS_HPP

#include "purification.h"
#include "tcgmblas_wrap.hpp"

namespace Purification
{
class DensityPurifierBase
  {
    protected:
      
      

      // dimensions
      size_t n_; 
      size_t n2_;
      bool trs4_;
      Matrix<double> P_fp64_;
      
      Timer* timer_;

      bool IsPP_ = false,IsP3_=false,IsP4_=false,IsGamma_=false;
      double traceP_ = 0 ,tracePP_ = 0 ,traceP3_ = 0,traceP4_ = 0,traceF_ = 0,traceG_ = 0;
      double gamma_ = 0.0;
      
    
    public:

      // 4th order trace resetting (TRS4) algorithm : passes back the number of purification cycles
      /////////////////////////////////////////////////
      /// \fn size_t PurifyTrs4(const double ElNum,const double thre_idempotency,const int maxit);
      /// \brief purify using Niklasson's 4th order trace resetting purification (TRS4)
      ///        passes back the number of purification cycles
      /// \param[in] ElNum : electron number
      /// \param[in] thre_idempotency : convergence criterion for idempotency
      /// \param[in] maxit : maximum number of iterations
      /////////////////////////////////////////////////
      int PurifyTrs4(const double ElNum,const double thre_idempotency,const int maxit);
 
      /////////////////////////////////////////////////
      /// \fn size_t PurifyTc2(const double ElNum,const double thre_idempotency,const int maxit);
      /// \brief purify using Niklasson's 2nd order trace correction purification (TC2)
      ///        passes back the number of purification cycles
      /// \param[in] ElNum : electron number
      /// \param[in] thre_idempotency : convergence criterion for idempotency
      /// \param[in] maxit : maximum number of iterations
      /////////////////////////////////////////////////
      int PurifyTc2(const double ElNum,const double thre_idempotency,const int maxit);
      
      /////////////////////////////////////////////////
      /// \fn double GetGamma(const double)
      /// \brief Computes gamma factor for TRS4
      /// \details This actually calls the Matrix multiplies 
      ///          and trace calls for P2,P3, and P4
      /// \param[in] elnum : target electron number
      /////////////////////////////////////////////////
      double GetGamma(const double);   // get gamma
      
      void printTmings()
      {
        std::vector<std::string> strings({"PP computation", 
        "P^3 calculation", "P4 computation","Raise Occupancy",
        "Lower Occupancy","Casting from FP32 to FP64","MixedStep TRS4",
        "Update Diagonal", "Compute Trace"});
        for (auto str : strings)
        {
            float t = timer_->get(str);
            if (t < 0) continue;
            std::cout << str << ":\t" << format_time(t) << std::endl;
        };
      }
       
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
      virtual double MixedStepTRS4() = 0;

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
      DensityPurifierBase(const size_t ndim, double* M, bool trs4) :  n_{ndim}, n2_{ndim*ndim}, trs4_{trs4}, P_fp64_{Shape(ndim, ndim), M, false} {};
      virtual ~DensityPurifierBase() {};

  };

}
#endif