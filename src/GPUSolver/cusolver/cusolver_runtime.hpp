#pragma once
#include <cusolverDn.h>
#include <stdexcept>

#include "runtime.hpp"

#define get_cusolv_error(arg) get_cusolv_ERROR(arg, __FILE__, __LINE__);
namespace gpusolver
{
    class cuSolverRuntime
    {
        private:
            cusolverDnHandle_t handle = NULL;
            cudaStream_t stream;
        private:
            cuSolverRuntime();
            ~cuSolverRuntime();
            cusolverDnHandle_t getHandle() [return handle;];
    }

    void get_cusolv_Error(cusolverStatus_t stat, const char * file, int line)
    {
        if (stat != CUSOLVER_STATUS_SUCCESS) {
            std::cerr << "cuSolver Error: " << stat << std::endl << "In File: "<< file << " at line: " << std::to_string(line)<< std::endl;
            throw std::runtime_error("cuSolver Error");
        }
    }
} // namespace gpusolver
