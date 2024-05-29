#ifndef TC_PURIFICATION_GPUCLASS_MIXED_HPP
#define TC_PURIFICATION_GPUCLASS_MIXED_HPP

#include "purification.h"
#include "../base.hpp"

namespace Purification
{

    class DensityPurifierGPUMixed : public DensityPurifierGPUBase
    {
    protected:
        Matrix<float> X_FP32;
        Matrix<float> tmp_FP32;
        /// @brief initial Fock Matrix of first iteration is used for delta Fock transform
        Matrix<double> F_ini;
        bool first_iter = true;
        /// @brief initial transformed Fock Matrix, used for delta Fock transform stays on GPU
        Matrix<double> F_ini_transform;

        Matrix<double> D_ini;
        /// @brief initial transformed Fock Matrix, used for delta Fock transform stays on GPU
        Matrix<double> D_ini_transform;

        Matrix<float> P_;
        Vector<double> P_diag_;
        Matrix<float> P2_;
        Vector<double> P2_diag_;
        Matrix<float> P3_;
        Vector<double> P3_diag_;
        Matrix<float> P4_;
        Vector<double> P4_diag_;

    private:
        // retrieve matrix trace from GPU
        /////////////////////////////////////////////////
        /// \fn double ComputeTrace(const double* Matrix);
        /// \brief Wrapper to compute trace (CPU or GPU). In mixed precision,
        ///        this just the vector storing the diagonal is passed in
        /// \param[in] pointer to matrix (FP64) either on host or device
        /////////////////////////////////////////////////
        double ComputeTrace(const Vector<double> &Vec);

        /////////////////////////////////////////////////
        /// \fn void UpdateDiagonal(float* Matrix);
        /// \brief This routine makes sure that the diagonal
        ///        elements never fall out of the range [0,1]
        /// \param[inout] pointer to matrix (FP32) either on host or device
        /////////////////////////////////////////////////
        void UpdateDiagonal(Vector<double> &Vec, Matrix<float> &mat);

    protected:
        /////////////////////////////////////////////////
        /// \fn double GetTraceP();
        /// \brief Get trace of current P
        /////////////////////////////////////////////////
        virtual double GetTraceP() override;

        /////////////////////////////////////////////////
        /// \fn double GetPP();
        /// \brief compute P*P and return trace
        /////////////////////////////////////////////////
        virtual double GetPP() override; // compute P*P     (+trace)

        /////////////////////////////////////////////////
        /// \fn double GetP3();
        /// \brief compute P*P*P and return trace
        /// \details forces GetPP(), if P*P is not available
        /////////////////////////////////////////////////
        virtual double GetP3() override; // compute P*P*P   (+trace)

        /////////////////////////////////////////////////
        /// \fn double GetP4();
        /// \brief compute P*P*P*P and return trace
        /// \details forces GetPP(), if P*P is not available
        /////////////////////////////////////////////////
        virtual double GetP4() override; // compute P*P*P*P (+trace)

        // update routines (return the trace)
        /////////////////////////////////////////////////
        /// \fn RaiseOccup2()
        /// \brief updates P (raising occupation) and returns new traceP
        /// \details update as: P=2P-P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double RaiseOccup2() override;

        /////////////////////////////////////////////////
        /// \fn LowerOccup2()
        /// \brief updates P (lowering occupation) and returns new traceP
        /// \details update as: P=P*P, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        virtual double LowerOccup2() override;

        /////////////////////////////////////////////////
        /// \fn MixedStepTRS4()
        /// \brief updates P (exactly setting occupation) and returns new traceP
        /// \details update as: P=F+gamma*G, performs no matrix multiply (uses stored matrices)
        /////////////////////////////////////////////////
        double MixedStepTRS4() override;

        /////////////////////////////////////////////////
        /// \fn MwWeeneyUpdate()
        /// \brief updates P and returns new traceP
        /// \details update as: 3P^2 - 2P^3
        /////////////////////////////////////////////////
        virtual double McWeeneyUpdate(const double) override;

    public:
        // constructors
        // density matrix can be passed in as host memory or device memory
        /////////////////////////////////////////////////
        /// \fn DensityPurifier *DensityPurifier(const size_t,double*,const int ipuri=PURIFICATION_TYPE_TC2,
        ///              const int prec=PURIFICATION_PRECISION_FP64,
        ///              const int dogpu=PURIFICATION_RUN_DEFAULT,
        ///              const int io=PURIFICATION_IO_HOST_FP64);
        /// \brief constructor for purification code
        ///
        /// \param[in] nmo      : number of orbitals
        /// \param[in,out] dens : pointer to density matrix (will be purified)
        /// \param[in] prec     : precision to be used
        /// \param[in] dogpu    : use  GPU or not
        /// \param[in] io       : where is the density come from (is memory on host or on device?)
        /////////////////////////////////////////////////
        DensityPurifierGPUMixed(const size_t ndim, int nP);
        ~DensityPurifierGPUMixed();

        void SetDensity(Matrix<double> &Dens) override;

        void GetDensity(Matrix<double> &Dens) override;

        /// @brief Perform Fock AO to MO transform on the device
        /// @param F Fock Matrix object
        virtual void TransformAO2MO(Matrix<double> &F) override;

       /// @brief Perform Density MO to AO transform on the device
        /// @param Dens Density Matrix object
        virtual void TransformMO2AO(Matrix<double> &Dens) override; 
    };

}
#endif