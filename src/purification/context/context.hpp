#ifndef TC_PURIFICATION_CONTEXT_HPP
#define TC_PURIFICATION_CONTEXT_HPP
#include <iostream>
#include <string>
#include <stdexcept>

namespace Purification
{

    class Context
    {
    public:
        // printlevel 0 silent, 1 minimal info, 2 verbose + timings
        const size_t prlevel;
        // maximum number of matrix matrix multiplies in iterative loop
        const int maxiter;
        // threshold for break in iterative loop
        const double thrPP;

    public:
        /// @brief print message to std out, with new line or not
        /// @param str : message to be printed
        /// @param new_line : wether to go to a new line or not
        void message(std::string str, bool new_line = true)
        {
            if (new_line)
                std::cout << str << std::endl;
            else
                std::cout << str;
        }

        /// @brief print error to stderr, throw runtime error
        /// @param str : error message
        void error(std::string str)
        {
            std::cerr << str << std::endl;
            throw std::runtime_error(str);
        }

        /// @brief Constructor for context
        /// @param prlev : printlevel
        /// @param maxit : maxiter
        /// @param thrP : thershold
        Context(const size_t prlev, const size_t maxit, const double thrP) : prlevel{prlev}, maxiter{(int)maxit}, thrPP{thrP} {};

        /// @brief destructor for context object
        ~Context(){};
    };
}
#endif