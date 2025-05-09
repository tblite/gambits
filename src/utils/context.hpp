#pragma once

#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>
#include <cstring>

    class ContextType
    {
    public:
        // printlevel 0 silent, 1 minimal info, 2 verbose + timings
        size_t prlevel;
        // maximum number of matrix matrix multiplies in iterative loop
        int maxiter;
        // threshold for break in iterative loop
        double thrPP;
    private:
        // vector of messages
        std::vector<std::string> messages;
        // vector of errors 
        std::vector<std::string> errors;
        // error flag
        bool error_flag = false;
        //Custom start line for messages
        std::string start_line = "Gambits: ";
        //Custom Error line for errors
        std::string error_line = "Gambits Error: ";
    public:
        /// @brief print message to std out, with new line or not
        /// @param str : message to be printed
        /// @param new_line : wether to go to a new line or not
        void message(std::string str, bool new_line = true)
        {
            if (new_line)
                messages.push_back(start_line + str + "\n");
            else
                messages.push_back(str);
        }

        /// @brief print error to stderr, throw runtime error
        /// @param str : error message
        void error(std::string str)
        {   if( errors.size() > 0)
            {
                errors.push_back(error_line + str + "\n");
            }
            else
            {
                errors.push_back(error_line + str);
            }
            
            error_flag = true;
        }

        bool CheckError()
        {
            return error_flag;   
        }

        void GetMessages(char* msgs)
        {
            std::string concat;
            for (auto msg : messages)
            {
                concat += msg;
            }
            messages.clear();
            strcpy(msgs, concat.c_str());
        }

        void GetErrors(char* errs)
        {
            std::string concat;
            for (auto err : errors)
            {
                concat += err;
            }
            errors.clear();
            error_flag = false;
            strcpy(errs, concat.c_str());
            
        }

        /// @brief Constructor for context
        /// @param prlev : printlevel
        /// @param maxit : maxiter
        /// @param thrP : thershold
        ContextType(const size_t prlev, const size_t maxit, const double thrP) : prlevel{prlev}, maxiter{(int)maxit}, thrPP{thrP} {
            
        };

        /// @brief destructor for context object
        ~ContextType(){};
    };
    
