#include "guesses.hpp"

namespace Purification
{
    DMPDensityGuess::DMPDensityGuess(size_t ndim, std::shared_ptr<BLASRuntime>& blas_rt) :
    ndim_{ndim}
    {
        blas_rt_ = blas_rt;
    };

    DMPDensityGuess::~DMPDensityGuess()
    {

    };
} // namespace Purification
