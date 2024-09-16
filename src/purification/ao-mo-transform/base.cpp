#include "base.hpp"

namespace Purification
{
    AOMOTransformer::AOMOTransformer(const int ndim, std::shared_ptr<BLASRuntime>& blas_rt, std::shared_ptr<Timer>& timer) :
    ndim_{ndim}, X_(Shape(ndim, ndim))
    {
        timer_ = timer;   
    };
    
    AOMOTransformer::~AOMOTransformer()
    {

    };

    void AOMOTransformer::SetTranformationMatrix(const double* X)
    {
        cpuBLAS::CopyVectors(X_.size(), X, X_.data());
    };
} // namespace Purification
