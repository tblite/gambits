#ifndef GAMBITS_CONTEXT_H_
#define GAMBITS_CONTEXT_H_
#include <cstddef>

typedef std::size_t size_t;
    //forward declaration
    class ContextType;
        
    extern "C" ContextType* SetupContext(const size_t prlev, const size_t maxit, const double thrP);
    
    extern "C" bool CheckError(ContextType* ptr);

    extern "C" void GetMessage(ContextType* ptr, char* msg);

    extern "C" void SetPrintLevel(ContextType* ptr, const size_t prlev);

    extern "C" void SetMaxIter(ContextType* ptr, const size_t maxit);

    extern "C" void SetThreshold(ContextType* ptr, const double thrP);

    extern "C" void GetError(ContextType* ptr, char* err);

    extern "C" void DeleteContext(ContextType* ptr);
#endif