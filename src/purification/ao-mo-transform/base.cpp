#include "base.hpp"

namespace Purification
{
    AOMOTransformer::AOMOTransformer(std::shared_ptr<BLASRuntime>& blas_rt)
    {
        
    };
    
    AOMOTransformer::~AOMOTransformer()
    {

    };

    void AOMOTransformer::SetTranformationMatrix(Matrix<double>& X)
    {
        X_ = std::move(X);
    };
} // namespace Purification
