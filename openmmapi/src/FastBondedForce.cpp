#include "FastBondedForce.h"
#include "FastGBKernels.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/AssertionUtilities.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/ForceImpl.h"

using namespace FastGB;
using namespace OpenMM;
using namespace std;

int FastBondedForce::addBond(int p1, int p2, double length, double k) {
    bonds.push_back({p1, p2, length, k});
    return (int) bonds.size() - 1;
}

int FastBondedForce::addTorsion(int p1, int p2, int p3, int p4, int periodicity, double phase, double k) {
    torsions.push_back({p1, p2, p3, p4, periodicity, phase, k});
    return (int) torsions.size() - 1;
}

void FastBondedForce::getBondParameters(int index, int& p1, int& p2, double& length, double& k) const {
    ASSERT_VALID_INDEX(index, bonds);
    const Bond& b = bonds[index];
    p1 = b.p1;
    p2 = b.p2;
    length = b.length;
    k = b.k;
}

void FastBondedForce::updateParametersInContext(Context& context) {
    throw OpenMMException("FastBondedForce does not support updateParametersInContext");
}

void FastBondedForce::getTorsionParameters(int index, int& p1, int& p2, int& p3, int& p4, int& periodicity,
                                           double& phase, double& k) const {
    ASSERT_VALID_INDEX(index, torsions);
    const Torsion& t = torsions[index];
    p1 = t.p1;
    p2 = t.p2;
    p3 = t.p3;
    p4 = t.p4;
    periodicity = t.periodicity;
    phase = t.phase;
    k = t.k;
}

namespace {

class FastBondedForceImpl : public ForceImpl {
public:
    explicit FastBondedForceImpl(const FastBondedForce& owner) : owner(owner) {}
    void initialize(ContextImpl& context) override {
        kernel = context.getPlatform().createKernel(CalcFastBondedForceKernel::Name(), context);
        kernel.getAs<CalcFastBondedForceKernel>().initialize(context.getSystem(), owner);
    }
    const FastBondedForce& getOwner() const override { return owner; }
    double calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) override {
        if ((groups & (1 << owner.getForceGroup())) != 0)
            return kernel.getAs<CalcFastBondedForceKernel>().execute(context, includeForces, includeEnergy);
        return 0.0;
    }
    map<string, double> getDefaultParameters() override { return {}; }
    vector<string> getKernelNames() override { return {CalcFastBondedForceKernel::Name()}; }
    vector<pair<int, int> > getBondedParticles() const override {
        vector<pair<int, int> > out;
        for (int i = 0; i < owner.getNumBonds(); i++) {
            int p1, p2;
            double l, k;
            owner.getBondParameters(i, p1, p2, l, k);
            out.push_back(make_pair(p1, p2));
        }
        return out;
    }

private:
    const FastBondedForce& owner;
    Kernel kernel;
};

} // namespace

ForceImpl* FastBondedForce::createImpl() const {
    return new FastBondedForceImpl(*this);
}
