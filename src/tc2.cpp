#include "purifier_class.hpp"
#include "tcgmblas_wrap.hpp"

namespace Purification
{
    //cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc      
  // 2nd order trace correcting (TC2) algorithm according to:
  // A. M. N. Niklasson, Phys. Rev. B 66, 155115 (2002).
  //cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc      
  // elnum : electron/occupation number to be enforced during canonical purification
  // thr   : convergece threshold
  // maxit : maximum number of iterations
  int DensityPurifier::PurifyTc2(const double elnum, const double thr, const int maxit)
  {
    if(n_ < 1) return 0;
  
    double traceP=this->GetTraceP();
 
    double errIdemp=1.e10; // initialize to something large
   
    int nmatmul=0;
  
    // ------ TC2
    // run purification cycles
    for(int ip = 0; ip < maxit ; ip++) 
    {
  
      // calculate P*P and its trace
      double tracePP=GetPP();
      // compute idempotency error via trace
      errIdemp=tracePP-traceP;
 
      // printf("trace P %12.8f PP %12.8f \n",traceP,tracePP); 
      // are we converged?  
      if( (errIdemp*errIdemp) < thr*thr ) break;
  
  
      // --- now purify/reset P
      if (traceP < elnum) 
      {
         traceP=RaiseOccup2();
      } 
      else 
      {
         traceP=LowerOccup2();
      }
      nmatmul=ip;
    }
    // ------ end of TC2 purification
  
  
    // free memory
    return nmatmul;
  
  }  
} // namespace Purification
