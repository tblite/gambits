#include "utils.hpp"
#include "../../src/Mixer/Broyden/broyden.hpp"

namespace Mixers
{

    using namespace cpuBLAS;
#ifdef _CUDA
    using namespace gpuBLAS;
#endif


    const int nao = 6;
    const int ndim = 32;
    const int memory = 250;
    const double alpha = 0.6;
    const double tolerance = 1e-5;

    template <typename T, typename blas_impl>
    std::pair<lahva::cpu::Vector<T>, std::vector<T>> RunBroyden(unsigned int seed, int max_iscf)
    {

        // Test vector
        lahva::cpu::Vector<T> q({0, 0.472704, -1.41735, 0.472325, 0.472325, -4.48473e-16, 0.163079, 0.163079,
                                 -4.63421e-16, -0.105628, 0.117393, -3.46412e-17, 0.117393, -0.105628, -0.0816275, 2.21078e-16,
                                 0.0408137, 5.34266e-16, -0.0814408, 0.0408137, -0.118496, 4.22336e-16, 0.215473, 0,
                                 -0.105374, -0.0969771, -0.118496, 0, -0.0969771, 3.157e-17, -0.105374, 0.215473});

        srand(seed);
        Broyden<T, blas_impl> *broyden = new Broyden<T, blas_impl>(ndim, memory, alpha, nao);
        broyden->DiffData(nullptr, q.data(), ndim);
        std::vector<T> errors;
        for (int iscf = 1; iscf < max_iscf; iscf++)
        {
            broyden->Next(nullptr, iscf, q.data());
            broyden->GetData(nullptr, q.data(), ndim);

            for (int i = 0; i < ndim; i++)
            {
                q[i] = q[i] + 0.01 * (0.5 - (T)rand() / RAND_MAX);
            }

            broyden->SetData(nullptr, q.data(), ndim);
            broyden->DiffData(nullptr, q.data(), ndim);
            T error = broyden->Error(nullptr, (T)0.0, iscf);
            errors.push_back(error);
        }
        delete broyden;

        return std::make_pair(q, errors);
    }

    int TestBroydenConvergenceReference()
    {
        unsigned int seed = (unsigned int)time(nullptr);
        #ifdef __INTEL_COMPILER
        auto broyden_result = RunBroyden<double, cpu_BLAS>(seed, 7);
        auto q = broyden_result.first;
        auto errors = broyden_result.second;
        #else
        auto [q, errors] = RunBroyden<double, cpu_BLAS>(seed, 7);
        #endif


        // Check that errors are reasonable
        if (errors.empty())
        {
            std::cout << "FAILED: In BroydenConvergenceReference the Broyden mixer did not give an error" << std::endl;
            return 1;
        }

        // Errors should be finite and reasonable
        for (double error : errors)
        {
            if (!std::isfinite(error))
            {
                std::cout << "FAILED: In BroydenConvergenceReference the Broyden mixer gave a non-finite error" << std::endl;
                return 1;
            }
        }

        // Check that q vector has only finite values
        for (int i = 0; i < ndim; i++)
        {
            if (!std::isfinite(q[i]))
            {
                std::cout << "FAILED: In BroydenConvergenceReference the Broyden vector contains a non-finite value at index " << i << std::endl;
                return 1;
            }
        }
        return 0;
    }

    template <typename T, typename blas_impl>
    int TestBroydenTemplateComparison()
    {

        unsigned int seed = (unsigned int)time(nullptr);
        
        #ifdef __INTEL_COMPILER
        auto broyden_result = RunBroyden<double, cpu_BLAS>(seed, 7);
        auto q_ref = broyden_result.first;
        auto errors_ref = broyden_result.second;

        auto broyden_result2 = RunBroyden<T, blas_impl>(seed, 7);
        auto q_test = broyden_result2.first;
        auto errors_test = broyden_result2.second;
        #else
        auto [q_ref, errors_ref] = RunBroyden<double, cpu_BLAS>(seed, 7);
        auto [q_test, errors_test] = RunBroyden<T, blas_impl>(seed, 7);
        #endif


        

        // Check that errors are reasonable
        if (errors_test.empty())
        {
            std::cout << "FAILED: In BroydenTemplateComparison the Broyden mixer did not give an error" << std::endl;
            return 1;
        }

        // Errors should be finite and reasonable
        for (double error : errors_test)
        {
            if (!std::isfinite(error))
            {
                std::cout << "FAILED: In BroydenTemplateComparison the Broyden mixer gave a non-finite error" << std::endl;
                return 1;
            }
        }

        // Check that the q-vector has only finite values
        for (int i = 0; i < q_test.size(); i++)
        {
            if (!std::isfinite(q_test[i]))
            {
                std::cout << "FAILED: In BroydenTemplateComparison the q-vector contains a non-finite value at index " << i << std::endl;
                return 1;
            }
        }

        // Check that the q-vectors are equal
        for (int i = 0; i < q_test.size(); i++)
        {
            if (std::abs(static_cast<double>(q_test[i]) - q_ref[i]) > tolerance)
            {
                std::cout << "FAILED: In BroydenTemplateComparison the q-vector is not equal to the reference q-vector at place " << i << std::endl;
                return 1;
            }
        }

        return 0;
    }

} // namespace Mixers

int main()
{
    int stat = 0;

    std::cout << "Running Broyden reference<double,cpu_BLAS> test" << std::endl;
    stat += Mixers::TestBroydenConvergenceReference();
    std::cout << "Running Broyden<float,cpu_BLAS> test" << std::endl;
    stat += Mixers::TestBroydenTemplateComparison<float, BLASwrap::cpuBLAS::cpu_BLAS>();

#ifdef _CUDA
    std::cout << "Running Broyden<double,gpu_BLAS> test" << std::endl;
    stat += Mixers::TestBroydenTemplateComparison<double, BLASwrap::gpuBLAS::gpu_BLAS>();
    std::cout << "Running Broyden<float,gpu_BLAS> test" << std::endl;
    stat += Mixers::TestBroydenTemplateComparison<float, BLASwrap::gpuBLAS::gpu_BLAS>();
#endif // _CUDA

    return stat;
}
