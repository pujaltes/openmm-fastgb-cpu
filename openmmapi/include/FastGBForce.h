#ifndef FASTGB_FASTGBFORCE_H_
#define FASTGB_FASTGBFORCE_H_

// FastGBForce: compiled OBC2 / GBneck2 / GB99dms implicit solvent as built by OpenMM's GBSAOBCForce or CustomGBForce
// templates. Every number is copied from the System by fastgb.convert(); nothing is hard-coded.
// Can also carry a fused NonbondedForce (reaction-field Coulomb, LJ, exceptions, dispersion).

#include "openmm/Force.h"
#include <map>
#include <string>
#include <vector>

namespace FastGB {

class FastGBForce : public OpenMM::Force {
public:
    enum NonbondedMethod { NoCutoff = 0, CutoffNonPeriodic = 1, CutoffPeriodic = 2 };

    FastGBForce();

    // --- GB particles: charge q, offset radius or, scaled offset radius sr, alpha, beta, gamma, neck-table index.
    int getNumParticles() const { return (int) particles.size(); }
    int addParticle(double charge, double offsetRadius, double scaledRadius, double alpha, double beta, double gamma,
                    int radiusIndex);
    void getParticleParameters(int index, double& charge, double& offsetRadius, double& scaledRadius, double& alpha,
                               double& beta, double& gamma, int& radiusIndex) const;
    void setParticleParameters(int index, double charge, double offsetRadius, double scaledRadius, double alpha,
                               double beta, double gamma, int radiusIndex);

    // --- Neck tables m0, d0 (Discrete2DFunction n x n, value(x, y) = table[x + n*y]).
    void setNeckTables(int numRadii, const std::vector<double>& m0, const std::vector<double>& d0);
    void getNeckTables(int& numRadii, std::vector<double>& m0, std::vector<double>& d0) const;

    // --- Scalar model parameters. Required for GB: offset, neckScale, neckCut, gbConstant, soluteDielectric,
    //     solventDielectric, kappa, saFactor, probeRadius, useSA (0/1), pairShift (1/rc as written in the expression).
    //     Optional gbsaobc (0/1): GBSAOBCForce's Reference semantics (engulfed term, r == cutoff included,
    //     gbConstant not needed: ONE_4PI_EPS0).
    void setModelParameter(const std::string& name, double value) { model[name] = value; }
    double getModelParameter(const std::string& name) const;
    bool hasModelParameter(const std::string& name) const { return model.count(name) != 0; }
    const std::map<std::string, double>& getModelParameters() const { return model; }

    // --- Nonbonded method and cutoff (shared by the GB pair sums and fused nonbonded terms).
    NonbondedMethod getNonbondedMethod() const { return method; }
    void setNonbondedMethod(NonbondedMethod m) { method = m; }
    double getCutoffDistance() const { return cutoff; }
    void setCutoffDistance(double c) { cutoff = c; }

    // --- Implementation: "reference" (double, straightforward) or "fast" (AVX-512).
    const std::string& getImplementation() const { return impl; }
    void setImplementation(const std::string& name) { impl = name; }

    // --- Fused NonbondedForce: reaction-field Coulomb + LJ (Lorentz-Berthelot) for non-excluded pairs within
    //     the cutoff, exceptions as plain Coulomb + LJ without cutoff. Model parameters: nbReactionFieldDielectric,
    //     nbDispersionCorrection (0/1), nbExceptionsPeriodic (0/1). Empty = no nonbonded part.
    int getNumNonbondedParticles() const { return (int) nbParticles.size(); }
    int addNonbondedParticle(double charge, double sigma, double epsilon);
    void getNonbondedParticleParameters(int index, double& charge, double& sigma, double& epsilon) const;
    int getNumExceptions() const { return (int) exceptions.size(); }
    int addException(int particle1, int particle2, double chargeProd, double sigma, double epsilon);
    void getExceptionParameters(int index, int& particle1, int& particle2, double& chargeProd, double& sigma,
                                double& epsilon) const;
    bool hasNonbonded() const { return !nbParticles.empty(); }

    bool usesPeriodicBoundaryConditions() const { return method == CutoffPeriodic; }

    struct ParticleInfo {
        double charge, offsetRadius, scaledRadius, alpha, beta, gamma;
        int radiusIndex;
    };
    struct NBParticleInfo {
        double charge, sigma, epsilon;
    };
    struct ExceptionInfo {
        int particle1, particle2;
        double chargeProd, sigma, epsilon;
    };

protected:
    OpenMM::ForceImpl* createImpl() const;

private:
    std::vector<ParticleInfo> particles;
    std::vector<NBParticleInfo> nbParticles;
    std::vector<ExceptionInfo> exceptions;
    int numRadii;
    std::vector<double> m0, d0;
    std::map<std::string, double> model;
    NonbondedMethod method;
    double cutoff;
    std::string impl;
};

} // namespace FastGB

#endif
