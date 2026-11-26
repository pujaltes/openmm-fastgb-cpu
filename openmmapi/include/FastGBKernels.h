#ifndef FASTGB_KERNELS_H_
#define FASTGB_KERNELS_H_

#include "FastBondedForce.h"
#include "FastGBForce.h"
#include "openmm/KernelImpl.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include <string>

namespace FastGB {

class CalcFastGBForceKernel : public OpenMM::KernelImpl {
public:
    static std::string Name() { return "CalcFastGBForce"; }
    CalcFastGBForceKernel(std::string name, const OpenMM::Platform& platform) : OpenMM::KernelImpl(name, platform) {}
    virtual void initialize(const OpenMM::System& system, const FastGBForce& force) = 0;
    virtual double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy) = 0;
    virtual void copyParametersToContext(OpenMM::ContextImpl& context, const FastGBForce& force) = 0;
};

class CalcFastBondedForceKernel : public OpenMM::KernelImpl {
public:
    static std::string Name() { return "CalcFastBondedForce"; }
    CalcFastBondedForceKernel(std::string name, const OpenMM::Platform& platform) : OpenMM::KernelImpl(name, platform) {}
    virtual void initialize(const OpenMM::System& system, const FastBondedForce& force) = 0;
    virtual double execute(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy) = 0;
};

} // namespace FastGB

#endif
