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
    using namespace lahva::cpu;
    using namespace BLASwrap::cpuBLAS;

    int AO2MOPure()
    {
        lahva::cpu::Matrix<double> Fock(Shape(6,6),getFockAO<double>());
        lahva::cpu::Matrix<double> X(Shape(6,6), getX<double>(), true);
        lahva::cpu::Matrix<double> FockMO(Shape(6,6), getFockMO<double>());
        lahva::cpu::Matrix<double> DensAO(Shape(6,6), getDensAO<double>());
        lahva::cpu::Matrix<double> DensMO(Shape(6,6), getDensMO<double>(), true);
        

        std::shared_ptr<CPURuntime> blas_rt = std::make_shared<CPURuntime>();
        std::shared_ptr<lahva::Timer> timer = std::make_shared<lahva::CPUTimer>();
        AOMOTransformerPure<BLASwrap::cpuBLAS::cpu_BLAS> transformer(6, blas_rt, timer);
        transformer.SetTransformationMatrix(X.data());
        transformer.TransformAO2MO(Fock);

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
        lahva::cpu::Matrix<double> Fock(Shape(6,6),getFockAOini<double>(), true);
        lahva::cpu::Matrix<double> X(Shape(6,6), getX<double>(), true);
        lahva::cpu::Matrix<double> FockMO(Shape(6,6), getFockMOini<double>(), true);
        lahva::cpu::Matrix<double> DensAO(Shape(6,6), getDensAOini<double>(), true);
        lahva::cpu::Matrix<double> DensMO(Shape(6,6), getDensMOini<double>(), true);
        

        std::shared_ptr<CPURuntime> blas_rt = std::make_shared<CPURuntime>();
        std::shared_ptr<lahva::Timer> timer = std::make_shared<lahva::CPUTimer>();
        AOMOTransformerIncremental<BLASwrap::cpuBLAS::cpu_BLAS> transformer(6, blas_rt, timer, true);
        transformer.SetTransformationMatrix(X.data());
        transformer.TransformAO2MO(Fock);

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
        if (!checkTensor(DensMO, DensAO, 1.0e-8, "Error when using MO2AO transformation."))
        {
            std::cout << "Error when using pure MO2AO transformation." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure MO2AO transformation passed." << std::endl;
        }

        Fock = lahva::cpu::Matrix<double>(Shape(6,6), getFockAO<double>());
        FockMO = lahva::cpu::Matrix<double>(Shape(6,6), getFockMO<double>());

        DensAO = lahva::cpu::Matrix<double>(Shape(6,6), getDensAO<double>());
        DensMO = lahva::cpu::Matrix<double>(Shape(6,6), getDensMO<double>(), true);

        transformer.TransformAO2MO(Fock);

        if (!checkTensor(Fock, FockMO, 1.0e-7, "Error when using AO2MO Incremental transformation."))
        {
            std::cout << "Error when using pure AO2MO transformation." << std::endl;
            return 1;
        }
        else
        {
            std::cout << "pure AO2MO transformation passed." << std::endl;
        }

        transformer.TransformMO2AO(DensMO);

        if (!checkTensor(DensMO, DensAO, 1.0e-7, "Error when using MO2AO Incremental transformation."))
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
        
} // namespace purification

int main()
{
    int stat = 0;
    stat += Purification::AO2MOPure();
    stat += Purification::AO2MOIncremental();
    return stat;
}