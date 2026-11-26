#include "internal/FastGBForceImpl.h"
#include "FastGBKernels.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"

using namespace FastGB;
using namespace OpenMM;
using namespace std;

void FastGBForceImpl::initialize(ContextImpl& context) {
    const System& system = context.getSystem();
    if (owner.getNumParticles() != system.getNumParticles())
        throw OpenMMException("FastGBForce must have exactly as many particles as the System it belongs to.");
    if (owner.getNonbondedMethod() != FastGBForce::NoCutoff) {
        double cutoff = owner.getCutoffDistance();
        if (owner.getNonbondedMethod() == FastGBForce::CutoffPeriodic) {
            Vec3 a, b, c;
            system.getDefaultPeriodicBoxVectors(a, b, c);
            if (a[1] != 0 || a[2] != 0 || b[0] != 0 || b[2] != 0 || c[0] != 0 || c[1] != 0)
                throw OpenMMException("FastGBForce supports only rectangular boxes.");
            if (cutoff > 0.5 * a[0] || cutoff > 0.5 * b[1] || cutoff > 0.5 * c[2])
                throw OpenMMException("FastGBForce: the cutoff distance cannot be greater than half the periodic box size.");
        }
    }
    kernel = context.getPlatform().createKernel(CalcFastGBForceKernel::Name(), context);
    kernel.getAs<CalcFastGBForceKernel>().initialize(system, owner);
}

double FastGBForceImpl::calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) {
    if ((groups & (1 << owner.getForceGroup())) != 0)
        return kernel.getAs<CalcFastGBForceKernel>().execute(context, includeForces, includeEnergy);
    return 0.0;
}

vector<pair<int, int> > FastGBForceImpl::getBondedParticles() const {
    // Like NonbondedForceImpl: exceptions mark bonded pairs (used to group molecules, e.g. for barostats/reporters).
    vector<pair<int, int> > bonds;
    for (int i = 0; i < owner.getNumExceptions(); i++) {
        int p1, p2;
        double q, sig, eps;
        owner.getExceptionParameters(i, p1, p2, q, sig, eps);
        bonds.push_back(make_pair(p1, p2));
    }
    return bonds;
}

vector<string> FastGBForceImpl::getKernelNames() {
    return {CalcFastGBForceKernel::Name()};
}

void FastGBForceImpl::updateParametersInContext(ContextImpl& context) {
    kernel.getAs<CalcFastGBForceKernel>().copyParametersToContext(context, owner);
    context.systemChanged();
}
