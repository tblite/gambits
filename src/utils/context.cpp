#include "context.hpp"
#include "context.h"

namespace context
{
    
    //forward declaration
    class Context;
        
    extern "C" Context* SetupContext(const size_t prlev, const size_t maxit, const double thrP)
    {
        return new Context(prlev, maxit, thrP);
    };

    extern "C" bool CheckError(Context* ptr)
    {
        return ptr->CheckError();
    };

    extern "C" void GetMessage(Context* ptr, char* msg)
    {
        ptr->GetMessages(msg);
    };

    extern "C" void SetPrintLevel(Context* ptr, const size_t prlev)
    {
        ptr->prlevel = prlev;
    };

    extern "C" void SetMaxIter(Context* ptr, const size_t maxit)
    {
        ptr->maxiter = maxit;
    };

    extern "C" void SetThreshold(Context* ptr, const double thrP)
    {
        ptr->thrPP = thrP;
    };

    extern "C" void GetError(Context* ptr, char* err)
    {
        ptr->GetErrors(err);
    };

    extern "C" void DeleteContext(Context* ptr)
    {
        delete ptr;
    };

} // n