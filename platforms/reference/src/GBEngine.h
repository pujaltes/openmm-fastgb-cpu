#ifndef FASTGB_GBENGINE_H_
#define FASTGB_GBENGINE_H_

// Engines evaluate the GB(+NB) energy and forces from double-precision unwrapped positions (ReferencePlatform data).
#include "openmm/System.h"
#include "openmm/Vec3.h"
#include <memory>
#include <string>
#include <vector>

namespace FastGB {

class FastGBForce;

// Everything the kernels need, copied out of a FastGBForce.
struct GBSetup {
    int numParticles = 0;
    std::vector<double> charge, offsetRadius, scaledRadius, alpha, beta, gamma;
    std::vector<int> radiusIndex;
    int numRadii = 0;
    std::vector<double> m0, d0;  // value(x, y) = table[x + numRadii*y]
    double offset, neckScale, neckCut, gbConstant, soluteDielectric, solventDielectric, kappa;
    double saFactor, probeRadius, pairShift;
    bool useSA;
    // obc: GBSAOBCForce's Reference semantics (engulfed term, Born-chain derivative without dL, gbConstant =
    // ONE_4PI_EPS0); neck: neckScale != 0; cutInclusive: pairs with r == cutoff interact (obc).
    bool obc, neck, cutInclusive;
    int method;     // FastGBForce::NonbondedMethod
    double cutoff;  // only meaningful when method != NoCutoff
    // Fused NonbondedForce (empty nbCharge = none). Pair terms for non-excluded pairs with r^2 <= rc^2 (as the
    // Reference neighbour list): ONE_4PI_EPS0 q q (1/r + krf r^2 - crf) + 4 eps ((s/r)^12 - (s/r)^6), LB mixing.
    bool hasNB = false;
    std::vector<double> nbCharge, nbHalfSigma, nbSqrtEps2;  // q, sigma/2, 2 sqrt(eps) (Reference's parameter layout)
    std::vector<std::vector<int> > exclusions;              // per atom: excluded partners (all exceptions)
    struct Exception { int i, j; double sigma, eps4, chargeProd; };
    std::vector<Exception> nbExceptions;                    // exceptions with nonzero chargeProd or epsilon
    double coulomb = 0, krf = 0, crf = 0, dispersionCoefficient = 0;
    bool exceptionsPeriodic = false;
    static GBSetup fromForce(const FastGBForce& force, const OpenMM::System& system);
};

class GBEngine {
public:
    virtual ~GBEngine() {}
    // Adds forces into `forces` (if includeForces) and returns the energy (0 if !includeEnergy is allowed).
    // `box` is the periodic box (rectangular) or nullptr.
    virtual double compute(const std::vector<OpenMM::Vec3>& pos, const OpenMM::Vec3* box,
                           std::vector<OpenMM::Vec3>& forces, bool includeForces, bool includeEnergy) = 0;
};

std::unique_ptr<GBEngine> makeReferenceEngine(const GBSetup& setup);
// NonbondedForce part in double, as OpenMM's Reference platform (pairs O(N^2) if includePairs; exceptions; dispersion)
double referenceNonbonded(const GBSetup& s, const std::vector<OpenMM::Vec3>& pos, const OpenMM::Vec3* box,
                          std::vector<OpenMM::Vec3>& forces, bool includeForces, bool includePairs);
std::unique_ptr<GBEngine> makeFastEngine(const GBSetup& setup);
std::unique_ptr<GBEngine> makeScalarEngine(const GBSetup& setup);
std::unique_ptr<GBEngine> makeAvx512Engine(const GBSetup& setup);  // platforms/fast (AVX-512 flags)

} // namespace FastGB

#endif
