// #include "lahva_wrap.hpp"
#include "utils.hpp"
#include "../../src/purification/polynomial-factory/base.hpp"
#include "../../src/purification/polynomial-factory/pure/poly.hpp"
#include "../../src/purification/polynomial-factory/mixed/poly.hpp"

namespace Purification
{
    using namespace BLASwrap;
    using namespace lahva::cpu;
    using namespace BLASwrap::cpuBLAS;
#ifdef _CUDA
    using namespace gpuBLAS;
    using namespace lahva::gpu;
#endif

    template <typename T, typename blas_impl>
    int PurePoly4()
    {
        using MyMatrix = typename TensorFactory<blas_impl>::template Matrix<double>;
        using MyVector = typename TensorFactory<blas_impl>::template Vector<double>;

        MyMatrix Unit(Shape(6, 6), 0.0);
        for (int i = 0; i < 6; i++)
        {
            Unit(i, i) = 1.0;
        }
        MyMatrix Dens(Shape(6, 6), 0.0);

        using Run = typename TensorFactory<blas_impl>::RunTime;

        std::shared_ptr<Run> blas_rt = std::make_shared<Run>();
        std::shared_ptr<lahva::Timer> timer = std::make_shared<lahva::CPUTimer>();

        PolynomialFactory4<T, blas_impl> poly(6, blas_rt, timer);

        poly.SetDensity(Unit);
        double trace = poly.GetPP();
        poly.GetGamma(6.0);
        poly.RaiseOccup2(1.0);
        poly.LowerOccup2(1.0);
        poly.GetDensity(Dens);

        if (check(trace, 6.0, 1.0e-8, "Error when using pure polynomial factory 4."))
        {
            std::cout << "pure polynomial 4 factory passed." << std::endl;
        }
        else
        {
            std::cout << "Error when using pure polynomial factory 4." << std::endl;
            return 1;
        }

        if (!checkTensor(Unit, Dens, 1.0e-8, "Error when using pure polynomial factory 4."))
        {
            std::cout << "Error when using pure polynomial factory 4." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure polynomial factory passed. 4" << std::endl;
        }

        return 0;
    }

    template <typename T, typename blas_impl>
    int PurePoly3()
    {
        using MyMatrix = typename TensorFactory<blas_impl>::template Matrix<double>;
        using MyVector = typename TensorFactory<blas_impl>::template Vector<double>;

        MyMatrix Unit(Shape(6, 6), 0.0);
        for (int i = 0; i < 6; i++)
        {
            Unit(i, i) = 1.0;
        }
        MyMatrix Dens(Shape(6, 6), 0.0);

        using Run = typename TensorFactory<blas_impl>::RunTime;

        std::shared_ptr<Run> blas_rt = std::make_shared<Run>();
        std::shared_ptr<lahva::Timer> timer = std::make_shared<lahva::CPUTimer>();

        PolynomialFactory3<T, blas_impl> poly(6, blas_rt, timer);

        poly.SetDensity(Unit);
        double trace = poly.GetPP();
        poly.McWeeneyUpdate(6.0);
        poly.GetDensity(Dens);

        if (check(trace, 6.0, 1.0e-8, "Error when using pure polynomial factory 4."))
        {
            std::cout << "pure polynomial 4 factory passed." << std::endl;
        }
        else
        {
            std::cout << "Error when using pure polynomial factory 4." << std::endl;
            return 1;
        }

        if (!checkTensor(Unit, Dens, 1.0e-8, "Error when using pure polynomial factory 4."))
        {
            std::cout << "Error when using pure polynomial factory 4." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure polynomial factory passed. 4" << std::endl;
        }

        return 0;
    }

    template <typename T, typename blas_impl>
    int PurePoly2()
    {
        using MyMatrix = typename TensorFactory<blas_impl>::template Matrix<double>;
        using MyVector = typename TensorFactory<blas_impl>::template Vector<double>;

        MyMatrix Unit(Shape(6, 6), 0.0);
        for (int i = 0; i < 6; i++)
        {
            Unit(i, i) = 1.0;
        }
        MyMatrix Dens(Shape(6, 6), 0.0);

        using Run = typename TensorFactory<blas_impl>::RunTime;

        std::shared_ptr<Run> blas_rt = std::make_shared<Run>();
        std::shared_ptr<lahva::Timer> timer = std::make_shared<lahva::CPUTimer>();

        PolynomialFactory2<T, blas_impl> poly(6, blas_rt, timer);

        poly.SetDensity(Unit);
        double trace = poly.GetPP();
        poly.RaiseOccup2(1.0);
        poly.LowerOccup2(1.0);
        poly.GetDensity(Dens);

        if (check(trace, 6.0, 1.0e-8, "Error when using pure polynomial factory."))
        {
            std::cout << "pure polynomial factory passed." << std::endl;
        }
        else
        {
            std::cout << "Error when using pure polynomial factory." << std::endl;
            return 1;
        }

        if (!checkTensor(Unit, Dens, 1.0e-8, "Error when using pure polynomial factory."))
        {
            std::cout << "Error when using pure polynomial factory." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure polynomial factory passed." << std::endl;
        }

        return 0;
    }

    template <typename blas_impl>
    int MixedPoly4()
    {
        using MyMatrix = typename TensorFactory<blas_impl>::template Matrix<double>;
        using MyVector = typename TensorFactory<blas_impl>::template Vector<double>;

        MyMatrix Unit(Shape(6, 6), 0.0);
        for (int i = 0; i < 6; i++)
        {
            Unit(i, i) = 1.0;
        }
        MyMatrix Dens(Shape(6, 6), 0.0);

        using Run = typename TensorFactory<blas_impl>::RunTime;

        std::shared_ptr<Run> blas_rt = std::make_shared<Run>();
        std::shared_ptr<lahva::Timer> timer = std::make_shared<lahva::CPUTimer>();

        Mixed::PolynomialFactory4<blas_impl> poly(6, blas_rt, timer);

        poly.SetDensity(Unit);
        double trace = poly.GetPP();
        poly.GetGamma(6.0);
        poly.RaiseOccup2(1.0);
        poly.LowerOccup2(1.0);
        poly.GetDensity(Dens);

        if (check(trace, 6.0, 1.0e-8, "Error when using pure polynomial factory 4."))
        {
            std::cout << "pure polynomial 4 factory passed." << std::endl;
        }
        else
        {
            std::cout << "Error when using pure polynomial factory 4." << std::endl;
            return 1;
        }

        if (!checkTensor(Unit, Dens, 1.0e-8, "Error when using pure polynomial factory 4."))
        {
            std::cout << "Error when using pure polynomial factory 4." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure polynomial factory passed. 4" << std::endl;
        }

        return 0;
    }

    template <typename blas_impl>
    int MixedPoly3()
    {
        using MyMatrix = typename TensorFactory<blas_impl>::template Matrix<double>;
        using MyVector = typename TensorFactory<blas_impl>::template Vector<double>;

        MyMatrix Unit(Shape(6, 6), 0.0);
        for (int i = 0; i < 6; i++)
        {
            Unit(i, i) = 1.0;
        }
        MyMatrix Dens(Shape(6, 6), 0.0);

        using Run = typename TensorFactory<blas_impl>::RunTime;

        std::shared_ptr<Run> blas_rt = std::make_shared<Run>();
        std::shared_ptr<lahva::Timer> timer = std::make_shared<lahva::CPUTimer>();

        Mixed::PolynomialFactory3<blas_impl> poly(6, blas_rt, timer);

        poly.SetDensity(Unit);
        double trace = poly.GetPP();
        poly.McWeeneyUpdate(6.0);
        poly.GetDensity(Dens);

        if (check(trace, 6.0, 1.0e-8, "Error when using pure polynomial factory 4."))
        {
            std::cout << "pure polynomial 4 factory passed." << std::endl;
        }
        else
        {
            std::cout << "Error when using pure polynomial factory 4." << std::endl;
            return 1;
        }

        if (!checkTensor(Unit, Dens, 1.0e-8, "Error when using pure polynomial factory 4."))
        {
            std::cout << "Error when using pure polynomial factory 4." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure polynomial factory passed. 4" << std::endl;
        }

        return 0;
    }

    template <typename blas_impl>
    int MixedPoly2()
    {
        using MyMatrix = typename TensorFactory<blas_impl>::template Matrix<double>;
        using MyVector = typename TensorFactory<blas_impl>::template Vector<double>;

        MyMatrix Unit(Shape(6, 6), 0.0);
        for (int i = 0; i < 6; i++)
        {
            Unit(i, i) = 1.0;
        }
        MyMatrix Dens(Shape(6, 6), 0.0);

        using Run = typename TensorFactory<blas_impl>::RunTime;

        std::shared_ptr<Run> blas_rt = std::make_shared<Run>();
        std::shared_ptr<lahva::Timer> timer = std::make_shared<lahva::CPUTimer>();

        Mixed::PolynomialFactory2< blas_impl> poly(6, blas_rt, timer);

        poly.SetDensity(Unit);
        double trace = poly.GetPP();
        poly.RaiseOccup2(1.0);
        poly.LowerOccup2(1.0);
        poly.GetDensity(Dens);

        if (check(trace, 6.0, 1.0e-8, "Error when using pure polynomial factory."))
        {
            std::cout << "pure polynomial factory passed." << std::endl;
        }
        else
        {
            std::cout << "Error when using pure polynomial factory." << std::endl;
            return 1;
        }

        if (!checkTensor(Unit, Dens, 1.0e-8, "Error when using pure polynomial factory."))
        {
            std::cout << "Error when using pure polynomial factory." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure polynomial factory passed." << std::endl;
        }

        return 0;
    }

} // namespace Purification

using namespace Purification;

int main()
{
    int stat = 0;
    stat += PurePoly2<double, cpuBLAS::cpu_BLAS>();
    stat += PurePoly2<float, cpuBLAS::cpu_BLAS>();
    stat += PurePoly3<double, cpuBLAS::cpu_BLAS>();
    stat += PurePoly3<float, cpuBLAS::cpu_BLAS>();
    stat += PurePoly4<double, cpuBLAS::cpu_BLAS>();
    stat += PurePoly4<float, cpuBLAS::cpu_BLAS>();
 #ifdef _CUDA   
    stat += PurePoly2<double, gpuBLAS::gpu_BLAS>();
    stat += PurePoly2<float, gpuBLAS::gpu_BLAS>();
    stat += PurePoly3<double, gpuBLAS::gpu_BLAS>();
    stat += PurePoly3<float, gpuBLAS::gpu_BLAS>();
    stat += PurePoly4<double, gpuBLAS::gpu_BLAS>();
    stat += PurePoly4<float, gpuBLAS::gpu_BLAS>();
    stat += MixedPoly2<gpuBLAS::gpu_BLAS>();
    stat += MixedPoly3<gpuBLAS::gpu_BLAS>();
    stat += MixedPoly4<gpuBLAS::gpu_BLAS>();
#endif
    return stat;
}