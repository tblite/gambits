#ifndef GPUSOLVER_CUSOLVER_RUNTIME_HPP_
#define GPUSOLVER_CUSOLVER_RUNTIME_HPP_
#include <cusolverDn.h>
#include <stdexcept>
#include <iostream>

#include "tcgmblas_wrap.hpp"

#define get_cusolv_error(arg) get_cusolv_ERROR(arg, __FILE__, __LINE__);
namespace gpusolver
{
    void get_cusolv_ERROR(cusolverStatus_t stat, const char *file, int line);
    
    class cuSolverRuntime
    {
    private:
        cusolverDnHandle_t handle = NULL;

    public:
        cuSolverRuntime();
        ~cuSolverRuntime();
        void setStream(const cudaStream_t& stream);
        cusolverDnHandle_t getHandle() { return handle; };
        cusolverDnHandle_t *getHandlePtr() { return &handle; }
    };

} // namespace gpusolver
#endif