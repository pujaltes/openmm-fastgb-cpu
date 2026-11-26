// Kernel factory and kernel for the Reference and CPU platforms (CpuPlatform derives from ReferencePlatform).
// Kernels use only the ReferencePlatform data API: double-precision, unwrapped positions and the double force array.
#include "FastGBForce.h"
#include "FastGBKernels.h"
#include "BondedKernel.h"
#include "GBEngine.h"
#include "openmm/KernelFactory.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/reference/ReferencePlatform.h"
#include "openmm/reference/SimTKOpenMMRealType.h"
#include "openmm/NonbondedForce.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include <cmath>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

namespace {

ReferencePlatform::PlatformData& platformData(ContextImpl& context) {
    return *static_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
}

class RefCalcFastGBForceKernel : public CalcFastGBForceKernel {
public:
    RefCalcFastGBForceKernel(string name, const Platform& platform) : CalcFastGBForceKernel(name, platform) {}

    void initialize(const System& system, const FastGBForce& force) override {
        GBSetup setup = GBSetup::fromForce(force, system);
        // Stock NonbondedForce's run-time box check (stock GBSAOBCForce and CustomGBForce have none)
        minBox = setup.hasNB && setup.method == FastGBForce::CutoffPeriodic ? 1.999999 * setup.cutoff : 0.0;
        const string& impl = force.getImplementation();
        if (impl == "reference")
            engine = makeReferenceEngine(setup);
        else if (impl == "fast")
            engine = makeFastEngine(setup);
        else if (impl == "scalar")
            engine = makeScalarEngine(setup);
        else
            throw OpenMMException("FastGBForce: unknown implementation '" + impl + "'");
    }

    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override {
        ReferencePlatform::PlatformData& data = platformData(context);
        const Vec3* box = data.periodicBoxVectors;
        if (box[0][0] < minBox || box[1][1] < minBox || box[2][2] < minBox)
            throw OpenMMException("The periodic box size has decreased to less than twice the nonbonded cutoff.");
        return engine->compute(*data.positions, box, *data.forces, includeForces, includeEnergy);
    }

    void copyParametersToContext(ContextImpl& context, const FastGBForce& force) override {
        initialize(context.getSystem(), force);
    }

private:
    unique_ptr<GBEngine> engine;
    double minBox = 0.0;
};

class FastGBKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(string name, const Platform& platform, ContextImpl& context) const override {
        if (name == CalcFastGBForceKernel::Name())
            return new RefCalcFastGBForceKernel(name, platform);
        if (name == CalcFastBondedForceKernel::Name())
            return createBondedKernel(name, platform);
        throw OpenMMException("FastGB: tried to create kernel with illegal name '" + name + "'");
    }
};

} // namespace

GBSetup GBSetup::fromForce(const FastGBForce& force, const System& system) {
    GBSetup s;
    s.numParticles = force.getNumParticles();
    for (int i = 0; i < s.numParticles; i++) {
        double q, orr, sr, a, b, g;
        int ri;
        force.getParticleParameters(i, q, orr, sr, a, b, g, ri);
        s.charge.push_back(q);
        s.offsetRadius.push_back(orr);
        s.scaledRadius.push_back(sr);
        s.alpha.push_back(a);
        s.beta.push_back(b);
        s.gamma.push_back(g);
        s.radiusIndex.push_back(ri);
    }
    force.getNeckTables(s.numRadii, s.m0, s.d0);
    for (int ri : s.radiusIndex)
        if (ri < 0 || ri >= s.numRadii)
            throw OpenMMException("FastGBForce: radius index out of range of the neck tables");
    s.offset = force.getModelParameter("offset");
    s.neckScale = force.getModelParameter("neckScale");
    s.neckCut = force.getModelParameter("neckCut");
    s.obc = force.hasModelParameter("gbsaobc") && force.getModelParameter("gbsaobc") != 0.0;
    s.neck = s.neckScale != 0.0;
    s.cutInclusive = s.obc;
    s.gbConstant = s.obc ? ONE_4PI_EPS0 : force.getModelParameter("gbConstant");
    s.soluteDielectric = force.getModelParameter("soluteDielectric");
    s.solventDielectric = force.getModelParameter("solventDielectric");
    s.kappa = force.getModelParameter("kappa");
    s.useSA = force.getModelParameter("useSA") != 0.0;
    s.saFactor = s.useSA ? force.getModelParameter("saFactor") : 0.0;
    s.probeRadius = s.useSA ? force.getModelParameter("probeRadius") : 0.0;
    s.method = (int) force.getNonbondedMethod();
    s.cutoff = force.getCutoffDistance();
    s.pairShift = s.method != FastGBForce::NoCutoff ? force.getModelParameter("pairShift") : 0.0;
    if (s.kappa < 0)
        throw OpenMMException("FastGBForce: kappa must be >= 0");
    s.hasNB = force.hasNonbonded();
    if (s.hasNB) {
        if (force.getNumNonbondedParticles() != s.numParticles)
            throw OpenMMException("FastGBForce: nonbonded particle count differs from GB particle count");
        NonbondedForce nb;  // only to get the dispersion coefficient exactly as OpenMM computes it
        for (int i = 0; i < s.numParticles; i++) {
            double q, sig, eps;
            force.getNonbondedParticleParameters(i, q, sig, eps);
            s.nbCharge.push_back(q);
            s.nbHalfSigma.push_back(0.5 * sig);
            s.nbSqrtEps2.push_back(2.0 * sqrt(eps));
            nb.addParticle(q, sig, eps);
        }
        s.exclusions.assign(s.numParticles, {});
        for (int k = 0; k < force.getNumExceptions(); k++) {
            int p1, p2;
            double q, sig, eps;
            force.getExceptionParameters(k, p1, p2, q, sig, eps);
            s.exclusions[p1].push_back(p2);
            s.exclusions[p2].push_back(p1);
            if (q != 0.0 || eps != 0.0)
                s.nbExceptions.push_back({p1, p2, sig, 4.0 * eps, q});
        }
        s.coulomb = ONE_4PI_EPS0;
        if (s.method != FastGBForce::NoCutoff) {
            const double epsRF = force.getModelParameter("nbReactionFieldDielectric");
            s.krf = pow(s.cutoff, -3.0) * (epsRF - 1.0) / (2.0 * epsRF + 1.0);
            s.crf = (1.0 / s.cutoff) * (3.0 * epsRF) / (2.0 * epsRF + 1.0);
        }
        s.exceptionsPeriodic = s.method == FastGBForce::CutoffPeriodic && force.getModelParameter("nbExceptionsPeriodic") != 0.0;
        if (s.method == FastGBForce::CutoffPeriodic && force.getModelParameter("nbDispersionCorrection") != 0.0) {
            nb.setNonbondedMethod(NonbondedForce::CutoffPeriodic);
            nb.setCutoffDistance(s.cutoff);
            nb.setUseSwitchingFunction(false);
            s.dispersionCoefficient = NonbondedForceImpl::calcDispersionCorrection(system, nb);
        }
    }
    return s;
}

extern "C" OPENMM_EXPORT void registerPlatforms() {}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    for (int i = 0; i < Platform::getNumPlatforms(); i++) {
        Platform& platform = Platform::getPlatform(i);
        if (dynamic_cast<ReferencePlatform*>(&platform) != nullptr) {
            platform.registerKernelFactory(CalcFastGBForceKernel::Name(), new FastGBKernelFactory());
            platform.registerKernelFactory(CalcFastBondedForceKernel::Name(), new FastGBKernelFactory());
        }
    }
}
