#include "utils.hpp"
#include <ctime>
#include "../../src/Mixer/DIIS/diis.hpp"

namespace Mixers
{

using namespace cpuBLAS;
#ifdef _CUDA
    using namespace gpuBLAS;
#endif

    const int nao = 6;
    const int ndim = nao * nao;
    const int memory = 5;
    const double alpha = 0.6;
    const double tolerance = 1e-5;

    template <typename T, typename blas_impl, typename io_prec>
    auto RunDIIS(unsigned int seed, int max_iscf)
    {

        // Test matrices
        lahva::cpu::Matrix<io_prec> Fock(Shape(nao, nao), {-0.64151500, 0.00251457, 0.00251457, -2.4666e-17, -0.66786100, -0.66786100,
                                                            0.00251457, -0.41976600, -0.00049882, 1.3541e-18, -0.39451800, -0.00649243,
                                                            0.00251457, -0.00049882, -0.41976600, 3.2723e-18, -0.00649243, -0.39451800,
                                                           -2.4669e-17, 1.3541e-18, 3.2723e-18, -0.41609900, 4.9785e-18, -6.4208e-18,
                                                           -0.66786100, -0.39451800, -0.00649243, 4.9785e-18, -0.36330200, -0.47645900,
                                                           -0.66786100, -0.00649243, -0.39451800, -6.4208e-18, -0.47645900, -0.36330200});

        lahva::cpu::Matrix<io_prec> Density(Shape(nao, nao), { 1.26816000, -0.38219300, -0.38219300, -3.9748e-17, 0.16798500, 0.16798500,
                                                              -0.38219300, 1.49375000, 0.17715700, -4.6235e-16, 0.47413400, -0.17017100,
                                                              -0.38219300, 0.17715700, 1.49375000, -5.6004e-16, -0.17017100, 0.47413400,
                                                              -3.9741e-17, -4.6235e-16, -5.6004e-16, 2.00000000, 8.5707e-16, 6.4067e-17,
                                                               0.16798500, 0.47413400, -0.17017100, 8.5707e-16, 0.23689800, -0.07840850,
                                                               0.16798500, -0.17017100, 0.47413400, 6.4067e-17, -0.07840850, 0.23689800});

        lahva::cpu::Matrix<io_prec> Overlap(Shape(nao, nao), {-0.74439100, 0.00000000, 0.00000000, 0.00000000, -0.71827400, -0.71827400,
                                                               0.00000000, -0.56874900, 0.00000000, 0.00000000, -0.43464000, 0.00000000,
                                                               0.00000000, 0.00000000, -0.56874900, 0.00000000, 0.00000000, -0.43464000,
                                                               0.00000000, 0.00000000, 0.00000000, -0.56874900, 0.00000000, 0.00000000,
                                                              -0.71827400, -0.43464000, 0.00000000, 0.00000000, -0.39043800, -0.48479600,
                                                              -0.71827400, 0.00000000, -0.43464000, 0.00000000, -0.48479600, -0.39043800});

        srand(seed);
        DIIS<T, blas_impl, io_prec> *diis = new DIIS<T, blas_impl, io_prec>(ndim, memory, alpha, nao);
        diis->SetOverlap(nullptr, Overlap.data());
        diis->SetData(nullptr, Fock.data(), ndim);

        std::vector<T> errors;
        for (int iscf = 2; iscf < max_iscf; iscf++)
        {
            for (int i = 0; i < nao * nao; i++)
            {
                Fock[i] = Fock[i] + 0.01 * (0.5 - (io_prec)rand() / RAND_MAX);
                Density[i] = Density[i] + 0.01 * (0.5 - (io_prec)rand() / RAND_MAX);
            }
            diis->SetData(nullptr, Fock.data(), ndim);
            diis->Next(nullptr, iscf, Density.data());
            diis->GetData(nullptr, Fock.data(), ndim);
            T error = diis->Error(nullptr, (T)0.0, iscf);
            errors.push_back(error);
        }
        delete diis;

        return std::make_pair(Fock, errors);
    }

    int TestDIISConvergenceReference()
    {
        unsigned int seed = (unsigned int)time(nullptr);
        #ifdef __INTEL_COMPILER
        auto diis_result = RunDIIS<double, cpu_BLAS, double>(seed, 7);
        auto Fock = diis_result.first;
        auto errors = diis_result.second;
        #else
        auto [Fock, errors] = RunDIIS<double, cpu_BLAS, double>(seed, 7);
        #endif


        // Check that errors are reasonable
        if (errors.empty())
        {
            std::cout << "FAILED: In DIISConvergenceReference the DIIS mixer did not give an error" << std::endl;
            return 1;
        }

        // Errors should be finite and reasonable
        for (double error : errors)
        {
            if (!std::isfinite(error))
            {
                std::cout << "FAILED: In DIISConvergenceReference the DIIS mixer gave a non-finite error" << std::endl;
                return 1;
            }
        }

        // Check that Fock matrix has only finite values
        for (int i = 0; i < Fock.size(); i++)
        {
            if (!std::isfinite(Fock[i]))
            {
                std::cout << "FAILED: In DIISConvergenceReference the Fock matrix contains a non-finite value at index " << i << std::endl;
                return 1;
            }
        }

        return 0;
    }

    template <typename T, typename blas_impl, typename io_prec>
    int TestDIISTemplateComparison()
    {

        unsigned int seed = (unsigned int)time(nullptr);

        #ifdef __INTEL_COMPILER
        auto diis_result = RunDIIS<double, cpu_BLAS, double>(seed, 7);
        auto Fock_ref = diis_result.first;
        auto errors_ref = diis_result.second;

        auto diis_result2 = RunDIIS<T, blas_impl, io_prec>(seed, 7);
        auto Fock_test = diis_result2.first;
        auto errors_test = diis_result2.second;
        #else
        auto [Fock_ref, errors_ref] = RunDIIS<double, cpu_BLAS, double>(seed, 7);
        auto [Fock_test, errors_test] = RunDIIS<T, blas_impl, io_prec>(seed, 7);
        #endif


        // Check that errors are reasonable
        if (errors_test.empty())
        {
            std::cout << "FAILED: In DIISTemplateComparison the DIIS mixer did not give an error" << std::endl;
            return 1;
        }

        // Errors should be finite and reasonable
        for (double error : errors_test)
        {
            if (!std::isfinite(error))
            {
                std::cout << "FAILED: In DIISTemplateComparison the DIIS mixer gave a non-finite error" << std::endl;
                return 1;
            }
        }

        // Check that Fock matrix has only finite values
        for (int i = 0; i < Fock_test.size(); i++)
        {
            if (!std::isfinite(Fock_test[i]))
            {
                std::cout << "FAILED: In DIISTemplateComparison the Fock matrix contains a non-finite value at index " << i << std::endl;
                return 1;
            }
        }

        // Check that Fock matrices are equal
        for (int i = 0; i < Fock_test.size(); i++)
        {
            if (std::abs(static_cast<double>(Fock_test[i]) - Fock_ref[i]) > tolerance)
            {
                std::cout << "FAILED: In DIISTemplateComparison the Fock matrix is not equal to the reference Fock matrix at place " << i << std::endl;
                return 1;
            }
        }

        return 0;
    }

} // namespace Mixers

int main()
{
    int stat = 0;

    std::cout << "Running DIIS reference<double,cpu_BLAS,double> test" << std::endl;
    stat += Mixers::TestDIISConvergenceReference();
    std::cout << "Running DIIS<double,cpu_BLAS,float> test" << std::endl;
    stat += Mixers::TestDIISTemplateComparison<double, BLASwrap::cpuBLAS::cpu_BLAS, float>();
    std::cout << "Running DIIS<float,cpu_BLAS,double> test" << std::endl;
    stat += Mixers::TestDIISTemplateComparison<float, BLASwrap::cpuBLAS::cpu_BLAS, double>();
    std::cout << "Running DIIS<float,cpu_BLAS,float> test" << std::endl;
    stat += Mixers::TestDIISTemplateComparison<float, BLASwrap::cpuBLAS::cpu_BLAS, float>();

#ifdef _CUDA
    std::cout << "Running DIIS<double,gpu_BLAS,double> test" << std::endl;
    stat += Mixers::TestDIISTemplateComparison<double, BLASwrap::gpuBLAS::gpu_BLAS, double>();
    std::cout << "Running DIIS<double,gpu_BLAS,float> test" << std::endl;
    stat += Mixers::TestDIISTemplateComparison<double, BLASwrap::gpuBLAS::gpu_BLAS, float>();
    std::cout << "Running DIIS<float,gpu_BLAS,double> test" << std::endl;
    stat += Mixers::TestDIISTemplateComparison<float, BLASwrap::gpuBLAS::gpu_BLAS, double>();
    std::cout << "Running DIIS<float,gpu_BLAS,float> test" << std::endl;
    stat += Mixers::TestDIISTemplateComparison<float, BLASwrap::gpuBLAS::gpu_BLAS, float>();
#endif // _CUDA

    return stat;
}