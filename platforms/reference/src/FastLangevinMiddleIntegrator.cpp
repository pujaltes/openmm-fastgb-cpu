#include "FastLangevinMiddleIntegrator.h"
#include "FastBondedForce.h"
#include "FastGBForce.h"
#include "openmm/CMMotionRemover.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/ForceImpl.h"
#include "openmm/reference/ReferencePlatform.h"
#include <algorithm>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

void FastLangevinMiddleIntegrator::initialize(ContextImpl& contextRef) {
    if (dynamic_cast<ReferencePlatform*>(&contextRef.getPlatform()) == nullptr)
        throw OpenMMException("FastLangevinMiddleIntegrator requires the Reference or CPU platform");
    // The stock kernel stays: it computes the kinetic energy and initializes the platform RNG whose state CPU
    // checkpoints carry, so checkpoints match stock ones.
    LangevinMiddleIntegrator::initialize(contextRef);
    const System& system = contextRef.getSystem();
    core.initialize(system);
    core.seed(getRandomNumberSeed(), contextRef.getStepCount());
    fused = true;
    cmFrequency = 0;
    for (int i = 0; i < system.getNumParticles(); i++)
        fused = fused && !system.isVirtualSite(i);
    for (ForceImpl* impl : contextRef.getForceImpls()) {
        const Force& f = impl->getOwner();
        const CMMotionRemover* cm = dynamic_cast<const CMMotionRemover*>(&f);
        fused = fused && (dynamic_cast<const FastGBForce*>(&f) || dynamic_cast<const FastBondedForce*>(&f) || cm);
        if (cm)
            cmFrequency = cmFrequency ? -1 : cm->getFrequency();
    }
    checked = false;
}

void FastLangevinMiddleIntegrator::loadCheckpoint(istream&) {
    core.seed(getRandomNumberSeed(), context->getStepCount());
}

// Stock order (LangevinMiddleIntegrator::step): updateContextState (CM motion removal), forces, update. Within one
// call nothing else touches the state between steps, so each update's thread region also prepares the next step:
// CM motion removal, the NaN check of the new positions and zeroed forces, each thread for its atoms.
void FastLangevinMiddleIntegrator::step(int steps) {
    if (context == nullptr)
        throw OpenMMException("This Integrator is not bound to a context!");
    ReferencePlatform::PlatformData& data = *static_cast<ReferencePlatform::PlatformData*>(context->getPlatformData());
    const vector<Vec3>& x = *data.positions;
    vector<Vec3>& F = *data.forces;
    const int groups = getIntegrationForceGroups();
    bool prepared = false;
    for (int i = 0; i < steps; i++) {
        if (!prepared)
            context->updateContextState();
        if (fused && checked) {
            // What the platform's force evaluation adds for these forces: the CPU platform's NaN check, zeroed forces.
            if (!prepared) {
                for (const Vec3& p : x)
                    if (p[0] != p[0] || p[1] != p[1] || p[2] != p[2])
                        throw OpenMMException("Particle coordinate is NaN.  For more information, see https://github.com/openmm/openmm/wiki/Frequently-Asked-Questions#nan");
                fill(F.begin(), F.end(), Vec3());
            }
            for (ForceImpl* impl : context->getForceImpls())
                impl->calcForcesAndEnergy(*context, true, false, groups);
        }
        else {
            context->calcForcesAndEnergy(true, false, groups);
            checked = true;
        }
        const bool next = fused && checked && cmFrequency >= 0 && i + 1 < steps;
        prepared = core.step(*context, *this, prepared ? cmFrequency : 0, next);
    }
}
