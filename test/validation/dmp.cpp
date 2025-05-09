#include "linalg.hpp"
#include "purification.h"
#include "context.h"

#include <initializer_list>
#include "../unit/utils.hpp"
#include <iostream>
#include <string>

using namespace Context;

namespace Purification
{
    using namespace lahva;
    int test_sp2(PurificationMethod method, PurificationRunmode mode, PurificationPrecision precision)
    
    {

        std::initializer_list<double> FAO({
            -0.6499886623, 0.006696532426, 0.006696532426, 2.994921055e-17, -0.6712840153, -0.6712840153, 
0.006696532426, -0.4409779322, -0.000484988072, -3.096750274e-19, -0.3956632778, -0.004199771993, 
0.006696532426, -0.000484988072, -0.4409779322, 1.400269126e-18, -0.004199771993, -0.3956632778, 
2.994921055e-17, -3.096750274e-19, 1.400269126e-18, -0.4383792033, 1.357504016e-17, 1.063863299e-17, 
-0.6712840153, -0.3956632778, -0.004199771993, 1.357504016e-17, -0.3634939413, -0.4776360133, 
-0.6712840153, -0.004199771993, -0.3956632778, 1.063863299e-17, -0.4776360133, -0.3634939413 

        });

        std::initializer_list<double> LX({
            -0.7109708115, 2.137784621e-16, 0.3586078203, -2.143485729e-15, -2.114539236, 1.417566285e-15, 
-0.05598909135, 0.5737136061, -0.6438875763, 1.538329398e-15, -0.6608930075, 1.053822071, 
-0.05598909135, -0.5737136061, -0.6438875763, 7.673451635e-15, -0.6608930075, -1.053822071, 
-1.110223025e-16, -5.329070518e-15, -7.022160631e-15, -1, 1.110223025e-16, -5.551115123e-17, 
-0.1702005568, 0.2807608391, -0.1032189885, -9.60514275e-16, 1.298282192, -2.119918457, 
-0.1702005568, -0.2807608391, -0.1032189885, 2.32229481e-15, 1.298282192, 2.119918457
        });

        std::initializer_list<double> DAO({
            1.161778538, -0.4506380704, -0.4506380704, -3.995552842e-16, 0.1699593594, 0.1699593594, 
-0.4506380704, 1.43054771, 0.1752967744, 1.639537325e-17, 0.5188693203, -0.1709449754, 
-0.4506380704, 0.1752967744, 1.43054771, -2.039952079e-16, -0.1709449754, 0.5188693203, 
-3.995552842e-16, 1.639537325e-17, -2.039952079e-16, 1.999999988, 1.257566694e-16, -1.009705729e-16, 
0.1699593594, 0.5188693203, -0.1709449754, 1.257566694e-16, 0.3060201552, -0.07306242447, 
0.1699593594, -0.1709449754, 0.5188693203, -1.009705729e-16, -0.07306242447, 0.3060201552
        });

        using MyMatrix = lahva::cpu::Matrix<double>;

        MyMatrix Fock(Shape(6, 6), FAO);
        MyMatrix X(Shape(6, 6), LX, true);
        MyMatrix DensRef(Shape(6, 6), DAO);
        MyMatrix Dens(Shape(6, 6), 0.0);

        Context* ctx;
        ctx = SetupContext(1, 100, 1.0e-7);
    
        if (ctx == nullptr)
        {
            std::cerr << "Error: Context setup failed." << std::endl;
            return 1;
        }

        DensityPurifierBase* purifier;

        purifier = SetupPurification(ctx, 6, method, mode, precision);
        if (purifier == nullptr)
        {
            std::cerr << "Error: Purification setup failed." << std::endl;
            return 1;
        }
        SetTransformationMatrix(ctx, purifier, X.data());

        GetDensityAO(ctx, purifier, Fock.data(), Dens.data(), 4);
        char * msg = new char[50];
        GetMessage(ctx, msg);
        std::string message(msg);
        std::cout << message << std::endl;
        if (CheckError(ctx))
        {
            std::cerr << "Error: Purification failed." << std::endl;
            delete[] msg;
            return 1;
        }
        // Check the result
        if (!checkTensor(Dens, DensRef, 1.0e-6, "Density aifter SP2 Purification"))
        {
            std::cerr << "Error: Density matrix does not match reference." << std::endl;
            return 1;
        }
        
        // Clean up
        Reset(purifier);
        DeletePurification(purifier);
        DeleteContext(ctx);
        delete msg;
        std::cout << "Purification test passed." << std::endl;
        return 0;

    }


} // namespace Purification

int main()
{
    int stat = 0;
    std::cout << "Testing SP2 Purification in FP64 on CPU" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_SP2, PURIFICATION_RUN_CPU, PURIFICATION_PRECISION_FP64);
    std::cout << "Testing SP2 Purification in FP64 on CPU with Acceleration" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_SP2_ACC, PURIFICATION_RUN_CPU, PURIFICATION_PRECISION_FP64);
    std::cout << "Testing TRS4 Purification in FP64 on CPU" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_TRS4, PURIFICATION_RUN_CPU, PURIFICATION_PRECISION_FP64);
#ifdef _CUDA
    std::cout << "Testing SP2 Purification in FP64 on GPU" << std::endl;    
    stat += Purification::test_sp2(PURIFICATION_TYPE_SP2, PURIFICATION_RUN_GPU, PURIFICATION_PRECISION_FP64);
    std::cout << "Testing SP2 Purification in FP64 on GPU with Acceleration" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_SP2_ACC, PURIFICATION_RUN_GPU, PURIFICATION_PRECISION_FP64);
    std::cout << "Testing TRS4 Purification in FP64 on GPU" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_TRS4, PURIFICATION_RUN_GPU, PURIFICATION_PRECISION_FP64);
    std::cout << "Testing SP2 Purification in FP32 on GPU" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_SP2, PURIFICATION_RUN_GPU, PURIFICATION_PRECISION_FP32);
    std::cout << "Testing SP2 Purification in FP32 on GPU with Acceleration" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_SP2_ACC, PURIFICATION_RUN_GPU, PURIFICATION_PRECISION_FP32);
    std::cout << "Testing TRS4 Purification in FP32 on GPU" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_TRS4, PURIFICATION_RUN_GPU, PURIFICATION_PRECISION_FP32);
    std::cout << "Testing SP2 Purification in Mixed on GPU" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_SP2, PURIFICATION_RUN_GPU, PURIFICATION_PRECISION_MIXED);
    std::cout << "Testing SP2 Purification in Mixed on GPU with Acceleration" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_SP2_ACC, PURIFICATION_RUN_GPU, PURIFICATION_PRECISION_MIXED);
    std::cout << "Testing TRS4 Purification in Mixed on GPU" << std::endl;
    stat += Purification::test_sp2(PURIFICATION_TYPE_TRS4, PURIFICATION_RUN_GPU, PURIFICATION_PRECISION_MIXED);
#endif
    return stat;
}