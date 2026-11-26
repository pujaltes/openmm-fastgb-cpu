#include "FastGBForce.h"
#include "internal/FastGBForceImpl.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/AssertionUtilities.h"

using namespace FastGB;
using namespace OpenMM;
using namespace std;

FastGBForce::FastGBForce() : numRadii(0), method(NoCutoff), cutoff(1.0), impl("fast") {}

int FastGBForce::addParticle(double charge, double offsetRadius, double scaledRadius, double alpha, double beta,
                             double gamma, int radiusIndex) {
    particles.push_back({charge, offsetRadius, scaledRadius, alpha, beta, gamma, radiusIndex});
    return (int) particles.size() - 1;
}

void FastGBForce::getParticleParameters(int index, double& charge, double& offsetRadius, double& scaledRadius,
                                        double& alpha, double& beta, double& gamma, int& radiusIndex) const {
    ASSERT_VALID_INDEX(index, particles);
    const ParticleInfo& p = particles[index];
    charge = p.charge;
    offsetRadius = p.offsetRadius;
    scaledRadius = p.scaledRadius;
    alpha = p.alpha;
    beta = p.beta;
    gamma = p.gamma;
    radiusIndex = p.radiusIndex;
}

void FastGBForce::setParticleParameters(int index, double charge, double offsetRadius, double scaledRadius,
                                        double alpha, double beta, double gamma, int radiusIndex) {
    ASSERT_VALID_INDEX(index, particles);
    particles[index] = {charge, offsetRadius, scaledRadius, alpha, beta, gamma, radiusIndex};
}

void FastGBForce::setNeckTables(int n, const vector<double>& m0_, const vector<double>& d0_) {
    if (n < 1 || (int) m0_.size() != n * n || (int) d0_.size() != n * n)
        throw OpenMMException("FastGBForce: neck tables must have numRadii^2 entries");
    numRadii = n;
    m0 = m0_;
    d0 = d0_;
}

void FastGBForce::getNeckTables(int& n, vector<double>& m0_, vector<double>& d0_) const {
    n = numRadii;
    m0_ = m0;
    d0_ = d0;
}

double FastGBForce::getModelParameter(const string& name) const {
    auto it = model.find(name);
    if (it == model.end())
        throw OpenMMException("FastGBForce: missing model parameter '" + name + "'");
    return it->second;
}

int FastGBForce::addNonbondedParticle(double charge, double sigma, double epsilon) {
    nbParticles.push_back({charge, sigma, epsilon});
    return (int) nbParticles.size() - 1;
}

void FastGBForce::getNonbondedParticleParameters(int index, double& charge, double& sigma, double& epsilon) const {
    ASSERT_VALID_INDEX(index, nbParticles);
    charge = nbParticles[index].charge;
    sigma = nbParticles[index].sigma;
    epsilon = nbParticles[index].epsilon;
}

int FastGBForce::addException(int particle1, int particle2, double chargeProd, double sigma, double epsilon) {
    exceptions.push_back({particle1, particle2, chargeProd, sigma, epsilon});
    return (int) exceptions.size() - 1;
}

void FastGBForce::getExceptionParameters(int index, int& particle1, int& particle2, double& chargeProd, double& sigma,
                                         double& epsilon) const {
    ASSERT_VALID_INDEX(index, exceptions);
    const ExceptionInfo& e = exceptions[index];
    particle1 = e.particle1;
    particle2 = e.particle2;
    chargeProd = e.chargeProd;
    sigma = e.sigma;
    epsilon = e.epsilon;
}

ForceImpl* FastGBForce::createImpl() const {
    return new FastGBForceImpl(*this);
}
