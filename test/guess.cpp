#include "common-ao.hpp"
#include "utils.hpp"
#include <initializer_list>
#include "../src/purification/density-guess/guesses.hpp"

namespace Purification
{
    using namespace BLASwrap;
    using namespace lahva::cpu;
    using namespace BLASwrap::cpuBLAS;

    int Gersgorin()
    {

        using MyMatrix = lahva::cpu::Matrix<double>;
        using MyVector = lahva::cpu::Vector<double>;
        std::initializer_list<double> list;
        getFockMO<double>(list);
        MyMatrix Fock(Shape(6,6), list);
        MyMatrix Dens(Shape(6,6), 0.0 );

        std::shared_ptr<CPURuntime> blas_rt = std::make_shared<CPURuntime>();
        Gershgorin gershgorin(6, blas_rt);
        gershgorin.GetInitialDensity(Fock, Dens, 4.0);

        MyVector diag = Dens.get_diagonal();
        diag.print();
        double diag_sum = diag.sum();
        if(!check(diag_sum, 4.0, 0.1, "Error when using Gersgorin density guess."))
        {
            std::cout << "Error when using Gersgorin density guess." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "Gersgorin density guess passed." << std::endl;
        }

        MyVector eig(6);
        SymEigenvalueDecomposition(*blas_rt, Fock, eig, 'V');

        double fmax = gershgorin.GetFMax();
        double fmin = gershgorin.GetFMin();

        if (fmin > eig[0])
        {
            std::cout << "Minimum is not lower bound" << std::endl;
            std::cout << "fmin: " << fmin << std::endl;
            std::cout << "eig[0]: " << eig[0] << std::endl;
            return 1;
        }

        if (fmax < eig[5])
        {
            std::cout << "Maximum is not upper bound" << std::endl;
            return 1;
        }

        return 0;
    }

#ifdef _CUDA
    int GersgorinGPU()
    {
        using MyMatrix = lahva::gpu::Matrix<double, CudaHostAllocator<double>, CudaDeviceAsyncAllocator<double>>;
        using MyVector = lahva::gpu::Vector<double, CudaHostAllocator<double>, CudaDeviceAsyncAllocator<double>>;
        std::initializer_list<double> list;
        getFockMO<double>(list);
        MyMatrix Fock(Shape(6,6), list);
        MyMatrix Dens(Shape(6,6), 0.0 );

        std::shared_ptr<CudaRuntime> blas_rt = std::make_shared<CudaRuntime>();
        GershgorinGPU gershgorin(6, blas_rt);
        gershgorin.GetInitialDensity(Fock, Dens, 4.0);

        MyVector diag(6);
        
        GetDiagonal(*blas_rt, Dens, diag);
        diag.copy2host(*blas_rt);
        blas_rt->synchronize();
        double diag_sum = diag.sum();
        if(!check(diag_sum, 4.0, 0.1, "Error when using Gersgorin density guess."))
        {
            std::cout << "Error when using Gersgorin density guess." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "Gersgorin density guess passed." << std::endl;
        }

        MyVector eig(6);
        SymEigenvalueDecomposition(Fock, eig, 'V');

        double fmax = gershgorin.GetFMax();
        double fmin = gershgorin.GetFMin();

        if (fmin > eig[0])
        {
            std::cout << "Minimum is not lower bound" << std::endl;
            return 1;
        }

        if (fmax < eig[5])
        {
            std::cout << "Maximum is not upper bound" << std::endl;
            return 1;
        }

        return 0;
    }
#endif
} // namespace Purification


int main()
{
    int stat = 0;
    stat += Purification::Gersgorin();
#ifdef _CUDA
    std::cout << "Gersgorin GPU" << std::endl;
    stat += Purification::GersgorinGPU();
#endif

    return stat;
}