//#include "lahva_wrap.hpp"
#include <initializer_list>
#include "common-ao.hpp"
#include "utils.hpp"

#include "../src/purification/ao-mo-transform/base.hpp"
#include "../src/purification/ao-mo-transform/pure.hpp"
#include "../src/purification/ao-mo-transform/incremental.hpp"

namespace Purification
{
    using namespace BLASwrap;
    using namespace lahva::gpu;
    using namespace BLASwrap::gpuBLAS;

    


    int PureAO2MO()
    {
        using MyMatrix = lahva::gpu::Matrix<double, CudaHostAllocator<double>, CudaDeviceAsyncAllocator<double>>;
        MyMatrix Fock(Shape(6,6),getFockAO<double>());
        MyMatrix X(Shape(6,6), getX<double>(), true);
        MyMatrix FockMO(Shape(6,6), getFockMO<double>());
        MyMatrix DensAO(Shape(6,6), getDensAO<double>());
        MyMatrix DensMO(Shape(6,6), getDensMO<double>(), true);
        

        std::shared_ptr<CudaRuntime> blas_rt = std::make_shared<CudaRuntime>();
        std::shared_ptr<lahva::Timer> timer = std::make_shared<lahva::CPUTimer>();
        AOMOTransformerPure<BLASwrap::gpuBLAS::gpu_BLAS> transformer(6, blas_rt, timer);
        transformer.SetTransformationMatrix(X.data());
        transformer.TransformAO2MO(Fock);

        Fock.copy2host(*blas_rt);
        blas_rt->synchronize();


        if (!checkTensor(Fock, FockMO, 1.0e-8, "Error when using AO2MO transformation."))
        {
            std::cout << "Error when using pure AO2MO transformation." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure AO2MO transformation passed." << std::endl;
        }

        transformer.TransformMO2AO(DensMO);
        DensMO.copy2host(*blas_rt);
        blas_rt->synchronize();
        if (!checkTensor(DensMO, DensAO, 1.0e-8, "Error when using MO2AO transformation."))
        {
            std::cout << "Error when using pure MO2AO transformation." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure MO2AO transformation passed." << std::endl;
        }

        return 0;

    };

    int AO2MOIncremental()
    {
        std::cout << "Incremental AO2MO transformation" << std::endl;
        using MyMatrix = lahva::gpu::Matrix<double, CudaHostAllocator<double>, CudaDeviceAsyncAllocator<double>>;
        MyMatrix Fock(Shape(6,6),getFockAOini<double>());
        MyMatrix X(Shape(6,6), getX<double>(), true);
        MyMatrix FockMO(Shape(6,6), getFockMOini<double>());
        MyMatrix DensAO(Shape(6,6), getDensAOini<double>());
        MyMatrix DensMO(Shape(6,6), getDensMOini<double>());
        

        std::shared_ptr<CudaRuntime> blas_rt = std::make_shared<CudaRuntime>(true);
        std::shared_ptr<lahva::Timer> timer = std::make_shared<lahva::CPUTimer>();
        

        AOMOTransformerIncremental<BLASwrap::gpuBLAS::gpu_BLAS> transformer(6, blas_rt, timer, true);
        transformer.SetTransformationMatrix(X.data());
        transformer.TransformAO2MO(Fock);

        Fock.copy2host(*blas_rt);
        blas_rt->synchronize();

        if (!checkTensor(Fock, FockMO, 1.0e-8, "Error when using incremental AO2MO transformation 1st cycle."))
        {
            std::cout << "Error when using pure AO2MO transformation." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure AO2MO transformation passed." << std::endl;
        }

        transformer.TransformMO2AO(DensMO);
        DensMO.copy2host(*blas_rt);
        blas_rt->synchronize();

        if (!checkTensor(DensMO, DensAO, 1.0e-8, "Error when using MO2AO transformation."))
        {
            std::cout << "Error when using pure MO2AO transformation." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure MO2AO transformation passed." << std::endl;
        }

        Fock = MyMatrix(Shape(6,6), getFockAO<double>());
        FockMO = MyMatrix(Shape(6,6), getFockMO<double>());

        DensAO = MyMatrix(Shape(6,6), getDensAO<double>());
        DensMO = MyMatrix(Shape(6,6), getDensMO<double>(), true);

        transformer.TransformAO2MO(Fock);

        Fock.copy2host(*blas_rt);
        blas_rt->synchronize();

        if (!checkTensor(Fock, FockMO, 1.0e-7, "Error when using AO2MO Incremental transformation."))
        {
            std::cout << "Error when using pure AO2MO transformation." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "Incremental AO2MO transformation passed." << std::endl;
        }

        transformer.TransformMO2AO(DensMO);
        
        DensMO.copy2host(*blas_rt);
        blas_rt->synchronize();

        if (!checkTensor(DensMO, DensAO, 1.0e-7, "Error when using MO2AO Incremental transformation."))
        {
            std::cout << "Error when using pure MO2AO transformation." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "Incremental MO2AO transformation passed." << std::endl;
        }

        return 0;
    };
        
} // namespace purification

int main()
{
    int stat = 0;
    stat += Purification::PureAO2MO();
    stat += Purification::AO2MOIncremental();
    return stat;
}