#ifndef GPUSOLVER_CSOLVER_RUNTIME_HPP_
#define GPUSOLVER_CSOLVER_RUNTIME_HPP_
#include <cusolverDn.h>
#include <stdexcept>
#include <iostream>

#include "tcgmblas_wrap.hpp"

#define get_cusolv_error(arg) get_cusolv_ERROR(arg, __FILE__, __LINE__);
namespace gpusolver
{
    void get_cusolv_ERROR(cusolverStatus_t stat, const char *file, int line)
    {
        if (stat != CUSOLVER_STATUS_SUCCESS)
        {
            std::cerr << "cuSolver Error: " << stat << std::endl
                      << "In File: " << file << " at line: " << std::to_string(line) << std::endl;
            throw std::runtime_error("cuSolver Error");
        }
    }

    class cuSolverRuntime
    {
    private:
        cusolverDnHandle_t handle = NULL;
        cudaStream_t stream;

    public:
        cuSolverRuntime();
        ~cuSolverRuntime();
        cusolverDnHandle_t getHandle() { return handle; };
        cusolverDnHandle_t *getHandlePtr() { return &handle; }
    };

} // namespace gpusolver
#endif