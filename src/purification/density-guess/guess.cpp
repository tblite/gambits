#include "guesses.hpp"

namespace Purification
{
    DMPDensityGuess::DMPDensityGuess(std::shared_ptr<BLASRuntime>& blas_rt)
    {
        blas_rt_ = blas_rt;
    };

    DMPDensityGuess::~DMPDensityGuess()
    {

    };
} // namespace Purification
