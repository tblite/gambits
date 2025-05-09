#ifndef GAMBITS_CONTEXT_H_
#define GAMBITS_CONTEXT_H_
#include <cstddef>

typedef std::size_t size_t;
#ifdef __cplusplus
namespace Context
{
#endif    
    //forward declaration
    class Context;
        
    extern "C" Context* SetupContext(const size_t prlev, const size_t maxit, const double thrP);
    
    extern "C" bool CheckError(Context* ptr);

    extern "C" void GetMessage(Context* ptr, char* msg);

    extern "C" void SetPrintLevel(Context* ptr, const size_t prlev);

    extern "C" void SetMaxIter(Context* ptr, const size_t maxit);

    extern "C" void SetThreshold(Context* ptr, const double thrP);

    extern "C" void GetError(Context* ptr, char* err);

    extern "C" void DeleteContext(Context* ptr);
#ifdef __cplusplus
} // namespace Context
#endif
#endif