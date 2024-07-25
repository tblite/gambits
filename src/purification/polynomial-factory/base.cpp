#include "base.hpp"

namespace Purification
{
    PolynomialFactory::PolynomialFactory(const size_t ndim, std::shared_ptr<BLASRuntime> &blas_rt, std::shared_ptr<Timer> &timer)
        {
            timer_ = timer;
            ndim_ = ndim;
        };
    
    PolynomialFactory::~PolynomialFactory()
    {

    };

} // namespace Purification
