#include <cstddef>

enum SmoothType
{
    SMOOTH_TYPE_MATAGA = 1,
    SMOOTH_TYPE_KLOPMAN = 2,
};

enum MeanType
{
    MEAN_TYPE_ARITHMETIC = 0,
    MEAN_TYPE_GEOMETRIC = 1,
    MEAN_TYPE_HARMONIC = 2,
};

namespace exchange
{
    //forward declaration
    class SQM_Indexer;
    class ExchangeModel;

    extern "C" SQM_Indexer* SetupIndexer(const int nat, const int nao, const int nsh, const int* aonum, const int* sh2at);

    extern "C" void DeleteIndexer(SQM_Indexer* indexer);

    extern "C" void ComputeGamma(SQM_Indexer* indexer, const double* xyz, const double* eta, const double scale, 
                      double* gamma, const MeanType mean, const SmoothType smooth);
    
    extern "C" ExchangeModel* SetupExchangeSQM(SQM_Indexer* indexer, const size_t allow_single, const size_t incremental);
    
    extern "C" void DeleteExchangeSQM(ExchangeModel* model);

    extern "C" void ComputeExchangeSQM(ExchangeModel* model, const double* Overlap, const double* Density, const double* gamma, double* Fock);
}