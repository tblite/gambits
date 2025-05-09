#include "context.hpp"
#include "context.h"

        
    extern "C" ContextType* SetupContext(const size_t prlev, const size_t maxit, const double thrP)
    {
        return new ContextType(prlev, maxit, thrP);
    };

    extern "C" bool CheckError(ContextType* ptr)
    {
        return ptr->CheckError();
    };

    extern "C" void GetMessage(ContextType* ptr, char* msg)
    {
        ptr->GetMessages(msg);
    };

    extern "C" void SetPrintLevel(ContextType* ptr, const size_t prlev)
    {
        ptr->prlevel = prlev;
    };

    extern "C" void SetMaxIter(ContextType* ptr, const size_t maxit)
    {
        ptr->maxiter = maxit;
    };

    extern "C" void SetThreshold(ContextType* ptr, const double thrP)
    {
        ptr->thrPP = thrP;
    };

    extern "C" void GetError(ContextType* ptr, char* err)
    {
        ptr->GetErrors(err);
    };

    extern "C" void DeleteContext(ContextType* ptr)
    {
        delete ptr;
    };
