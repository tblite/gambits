#include "cusolver_runtime.hpp"

namespace gpusolver
{
    cuSolverRuntime::cuSolverRuntime()
    {
        get_cusolv_error(cusolverDnCreate(&handle));
        get_cuda_error(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        get_cusolv_error(cusolverDnSetStream(handle, stream));
    }

    cuSolverRuntime::~cuSolverRuntime()
    {
        get_cusolv_error(cusolverDnDestroy(handle));
        get_cuda_error(cudaStreamDestroy(stream));
        get_cuda_error(cudaDeviceReset());
    }
} // namespace gpusolver
