#ifndef FASTGB_FASTGBFORCEIMPL_H_
#define FASTGB_FASTGBFORCEIMPL_H_

#include "FastGBForce.h"
#include "openmm/Kernel.h"
#include "openmm/internal/ForceImpl.h"
#include <string>
#include <utility>
#include <vector>

namespace FastGB {

class FastGBForceImpl : public OpenMM::ForceImpl {
public:
    explicit FastGBForceImpl(const FastGBForce& owner) : owner(owner) {}
    void initialize(OpenMM::ContextImpl& context) override;
    const FastGBForce& getOwner() const override { return owner; }
    double calcForcesAndEnergy(OpenMM::ContextImpl& context, bool includeForces, bool includeEnergy,
                               int groups) override;
    std::map<std::string, double> getDefaultParameters() override { return {}; }
    std::vector<std::string> getKernelNames() override;
    void updateParametersInContext(OpenMM::ContextImpl& context);
    std::vector<std::pair<int, int> > getBondedParticles() const override;

private:
    const FastGBForce& owner;
    OpenMM::Kernel kernel;
};

} // namespace FastGB

#endif
