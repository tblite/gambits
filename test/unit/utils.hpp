#pragma once
#include <linalg.hpp>
#include <float.h>

#include <numeric>
#include <algorithm>
#include <cmath>
#include <limits>
#include <complex>
#include <iostream>

using namespace lahva;

template <typename T>
bool compareNumbers(T a, T b, int n)
{
    return abs(a - b) < std::pow(10.0, n) * std::max(
    std::numeric_limits<T>::epsilon() * std::max(abs(a), abs(b)),
    std::numeric_limits<T>::denorm_min()
);
}
template<typename T, typename U>
bool check(T actual, U expected, const char* msg)
{
    if (expected == actual) {
        return true;
    }
    fprintf(stderr, "[Fatal] %s: expected %d, got %d\n", msg, expected, actual);
    return false;
}

template<typename T, typename U>
bool check(T actual, U expected, double tol, const char* msg)
{
    if (abs(expected - actual) < tol) {
        return true;
    }
    fprintf(stderr, "[Fatal] %s: expected %3.7f, got %3.7f\n", msg, expected, actual);
    return false;
}
template<typename T>
bool check(std::complex<T> actual, std::complex<T> expected, std::complex<T> tol, const char* msg)
{
    if (abs(expected.real() - actual.real()) < tol.real() && abs(expected.imag() - actual.imag()) < tol.imag()) {
        return true;
    }
    std::cerr << "[Fatal] " << msg << ": expected " << expected <<" , got " << actual << std::endl;;
    return false;
}

template<typename T>
bool checkTensor(Tensor<T>& actual, Tensor<T>& expected, T tol, const char *msg)
{
    for (int i = 0; i != actual.size(); i++) {
        if (!check(actual[i], expected[i], tol, msg)) {
            return false;
        }
    }
    return true;
};


template <typename TYPE>
constexpr TYPE getTypeMax()
{
    // fprintf(OUTPUT, "OzBLAS error: TYPE is not specified in getTypeMax.\n");
    return 0;
}
template <>
constexpr float getTypeMax<float>()
{
    return FLT_MAX;
}
template <>
constexpr double getTypeMax<double>()
{
    return DBL_MAX;
}

// -------------------------------------
// getTypeMin
// -------------------------------------
template <typename TYPE>
constexpr TYPE getTypeMin()
{
    // fprintf(OUTPUT, "OzBLAS error: TYPE is not specified in getTypeMin.\n");
    return 0;
}
template <>
constexpr float getTypeMin<float>()
{
    return FLT_MIN;
}
template <>
constexpr double getTypeMin<double>()
{
    return DBL_MIN;
}