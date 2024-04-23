#ifndef TC_PURIFICATION_CLASS_HPP
#define TC_PURIFICATION_CLASS_HPP

#include "purification.h"
#include "tcgmblas_wrap.hpp"

namespace Purification
{
class DensityPurifier
  {
    protected:
      int dogpu_;             // are we using GPUs? 0: no, 1
      int io_precision_;      // single (fp32) = 1 ; double (fp64) = 2
      int io_density_;        // is the density, which is passed gcout, on the host or on the device (0 = host (default), 1= device)
      int purification_type_; // which purification is used
      int precision_;         // precision type 

      GPUTimer timer_;

      // dimensions
      size_t n_; 
      size_t n2_;
      bool IsPP_ = false,IsP3_=false,IsP4_=false,IsGamma_=false;
      double traceP_ = 0 ,tracePP_ = 0 ,traceP3_ = 0,traceP4_ = 0,traceF_ = 0,traceG_ = 0;
      Matrix<double> P_fp64_; 
      
      
      int gridSize_; // used to collect the trace on GPU
      CudaRuntime cudart_;
      // routines to keep track if polynomials or gamma has been computed in the current iteration already
      // this is intended to improve efficiency (avoid matrix multiplies) 
      
  
      // traces
      
      
      Vector<double> trace_;// host & device storage for matrix trace cumulants    
      // gamma for the 4th order polynomial update
      double gamma_;

      // cublas symm stuff - we need symm for stability reasons
      cublasSideMode_t  lcu_ = CUBLAS_SIDE_LEFT, rcu_ = CUBLAS_SIDE_RIGHT;
      cublasFillMode_t  upcu_ = CUBLAS_FILL_MODE_UPPER ,locu_ = CUBLAS_FILL_MODE_LOWER;

      CBLAS_SIDE  l_ = CblasLeft, r_ = CblasRight;
      CBLAS_UPLO up_ = CblasUpper ,lo_ = CblasLower;

      // host variables
      // double precision
      // density (on CPU)
      // Matrices to intermediates (CPU)
      Matrix<double> P2_fp64_;
      Matrix<double> P3_fp64_;
      Matrix<double> P4_fp64_;

      Vector<double> Pdiag_fp64_, P2diag_fp64_, P3diag_fp64_, P4diag_fp64_;

      // single precision
      Matrix<float> P_fp32_; // density (on CPU)
      // Matrices to intermediates (CPU)
      Matrix<float> P2_fp32_;
      Matrix<float> P3_fp32_;
      Matrix<float> P4_fp32_;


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
      /// \fn double GetTraceP(); 
      /// \brief Get trace of current P
      /////////////////////////////////////////////////
      virtual double GetTraceP();              

      /////////////////////////////////////////////////
      /// \fn double GetGamma(const double)
      /// \brief Computes gamma factor for TRS4
      /// \details This actually calls the Matrix multiplies 
      ///          and trace calls for P2,P3, and P4
      /// \param[in] elnum : target electron number
      /////////////////////////////////////////////////
      double GetGamma(const double);   // get gamma

      /////////////////////////////////////////////////
      /// \fn double GetPP();
      /// \brief compute P*P and return trace
      /////////////////////////////////////////////////
      double GetPP();                  // compute P*P     (+trace)

      /////////////////////////////////////////////////
      /// \fn double GetP3();
      /// \brief compute P*P*P and return trace
      /// \details forces GetPP(), if P*P is not available
      /////////////////////////////////////////////////
      double GetP3();                  // compute P*P*P   (+trace)

      /////////////////////////////////////////////////
      /// \fn double GetP4();
      /// \brief compute P*P*P*P and return trace     
      /// \details forces GetPP(), if P*P is not available
      /////////////////////////////////////////////////
      double GetP4();                  // compute P*P*P*P (+trace)

      // update routines (return the trace)
      /////////////////////////////////////////////////
      /// \fn RaiseOccup2()
      /// \brief updates P (raising occupation) and returns new traceP
      /// \details update as: P=2P-P*P, performs no matrix multiply (uses stored matrices)
      /////////////////////////////////////////////////
      double RaiseOccup2();

      /////////////////////////////////////////////////
      /// \fn LowerOccup2()
      /// \brief updates P (lowering occupation) and returns new traceP
      /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
      /////////////////////////////////////////////////
      double LowerOccup2();

      /////////////////////////////////////////////////
      /// \fn MixedStepTRS4()
      /// \brief updates P (exactly setting occupation) and returns new traceP
      /// \details update as: P=F+gamma*G, performs no matrix multiply (uses stored matrices)
      /////////////////////////////////////////////////
      double MixedStepTRS4();

      // retrieve matrix trace from GPU
      /////////////////////////////////////////////////
      /// \fn double ComputeTrace(const double* Matrix);
      /// \brief Wrapper to compute trace (CPU or GPU). In mixed precision,
      ///        this just the vector storing the diagonal is passed in
      /// \param[in] pointer to matrix (FP64) either on host or device
      /////////////////////////////////////////////////
      double ComputeTrace(const Matrix<double>& Matrix);

      // retrieve matrix trace from GPU
      /////////////////////////////////////////////////
      /// \fn double ComputeTrace(const float* Matrix);
      /// \brief Wrapper to compute trace (CPU or GPU)
      /// \param[in] pointer to matrix (FP32) either on host or device
      /////////////////////////////////////////////////
      double ComputeTrace(const Matrix<float>& Matrix); // we accumulate in double

      // retrieve matrix trace from GPU
      /////////////////////////////////////////////////
      /// \fn double ComputeTrace(const double* Matrix);
      /// \brief Wrapper to compute trace (CPU or GPU). In mixed precision,
      ///        this just the vector storing the diagonal is passed in
      /// \param[in] pointer to matrix (FP64) either on host or device
      /////////////////////////////////////////////////
      double ComputeTrace(const Vector<double>& diag);

      /////////////////////////////////////////////////
      /// \fn void UpdateDiagonal(double* Matrix);
      /// \brief This routine makes sure that the diagonal 
      ///        elements never fall out of the range [0,1]
      /// \param[inout] pointer to matrix (FP64) either on host or device
      /// \param[inout] optional: pointer to matrix (FP32) - used in mixed precision scheme only
      /////////////////////////////////////////////////
      void UpdateDiagonal(Vector<double>& diag, Matrix<float>& mat);

      /////////////////////////////////////////////////
      /// \fn void UpdateDiagonal(float* Matrix);
      /// \brief This routine makes sure that the diagonal 
      ///        elements never fall out of the range [0,1]
      /// \param[inout] pointer to matrix (FP32) either on host or device
      /////////////////////////////////////////////////
      void UpdateDiagonal(Matrix<float>& mat);

      /////////////////////////////////////////////////
      /// \fn void UpdateDiagonal(Matrix<double>& mat);
      /// \brief This routine makes sure that the diagonal 
      ///        elements never fall out of the range [0,1]
      /// \param[inout] mat matrix (FP64) either on host or device
      /////////////////////////////////////////////////
      void UpdateDiagonal(Matrix<double>& mat);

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
      DensityPurifier(const size_t ndim, double* M,const int ipuri=PURIFICATION_TYPE_TC2, 
                      const int prec=PURIFICATION_PRECISION_FP64, 
                      const int dogpu=PURIFICATION_RUN_DEFAULT,
                      const int io=PURIFICATION_IO_HOST_FP64);
      ~DensityPurifier();

      /// \fn void   Fp32toFp64();
      /// \brief cast single precision matrices (on device) to double
      void Fp32toFp64(const bool realloc_intermediates=true);

      // Purify the density (calls TRS4 or TC2 purification)
      /// \fn size_t Purify(const double ElNum,const double thre_idempotency,const int maxit);
      ///
      /// \brief Purify the density (calls TRS4 or TC2 purification, depending on constructor)
      ///
      /// \param[in] ElNum : electron number
      /// \param[in] thre_idempotency : convergence criterion for idempotency
      /// \param[in] maxit : maximum number of iterations
      int Purify(const double ElNum,const double thre_idempotency=1.e-4,const size_t maxit=200);

      Matrix<double> getDensity() {
        if (P_fp64_.alloc_on_device()) 
        P_fp64_.copy2host(cudart_);
        return P_fp64_;};
  };

}
#endif