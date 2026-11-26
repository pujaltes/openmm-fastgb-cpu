// impl="reference": exact GB (+ fused nonbonded) Hamiltonian in double precision. It is the algebra check
// for the fast kernel and agrees with OpenMM's Reference platform to ~1e-12.
#include "GBEngine.h"
#include "FastGBForce.h"
#include <cmath>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

namespace {

inline double step(double x) { return x >= 0.0 ? 1.0 : 0.0; }  // Lepton step(): 1 for x >= 0

class ReferenceGBEngine : public GBEngine {
public:
    explicit ReferenceGBEngine(const GBSetup& s) : s(s) {}
    static constexpr bool includePairs = true;

    // Descreening integrand of atom i by atom j and its r-derivative (Lepton's branch conventions at kinks).
    void pairI(int i, int j, double r, double& T, double& dT) const {
        T = dT = 0.0;
        const double or1 = s.offsetRadius[i], sr2 = s.scaledRadius[j];
        if (s.obc) {  // ReferenceObc's arithmetic: T = term/2, dT = -t3 (dL/dr dropped, engulfed term not derived)
            if (or1 < r + sr2) {
                const double rInverse = 1.0 / r, D = fabs(r - sr2);
                const double l = 1.0 / (or1 > D ? or1 : D), u = 1.0 / (r + sr2), l2 = l * l, u2 = u * u;
                const double ratio = log(u / l);
                double term = l - u + 0.25 * r * (u2 - l2) + (0.5 * rInverse * ratio)
                              + (0.25 * sr2 * sr2 * rInverse) * (l2 - u2);
                if (or1 < sr2 - r)
                    term += 2.0 * (1.0 / or1 - l);
                T = 0.5 * term;
                dT = -(0.125 * (1.0 + sr2 * sr2 * (rInverse * rInverse)) * (l2 - u2)
                       + 0.25 * ratio * (rInverse * rInverse));
            }
            return;
        }
        if (step(r + sr2 - or1) != 0.0) {
            const double U = r + sr2, D = fabs(r - sr2), L = max(or1, D);
            const double dD = (step(r - sr2) * 2.0 - 1.0);
            const double dL = step(or1 - D) != 0.0 ? 0.0 : dD;  // d max(or1, D)/dr = select(step(or1-D), 0, dD)
            const double iL = 1.0 / L, iU = 1.0 / U, lg = log(L / U);
            const double a = r - sr2 * sr2 / r, b = iU * iU - iL * iL;
            T = 0.5 * (iL - iU + 0.25 * a * b + 0.5 * lg / r);
            const double da = 1.0 + sr2 * sr2 / (r * r);
            const double db = -2.0 * iU * iU * iU + 2.0 * iL * iL * iL * dL;
            dT = 0.5 * (-dL * iL * iL + iU * iU + 0.25 * (da * b + a * db) + 0.5 * ((dL * iL - iU) / r - lg / (r * r)));
        }
        const double radius1 = or1 + s.offset, radius2 = s.offsetRadius[j] + s.offset;
        if (s.neck && step(radius1 + radius2 + s.neckCut - r) != 0.0) {
            const int k = s.radiusIndex[i] + s.numRadii * s.radiusIndex[j];
            const double m0 = s.m0[k], x = r - s.d0[k], x2 = x * x, x5 = x2 * x2 * x;
            const double den = 1.0 + 100.0 * x2 + 0.3 * 1000000.0 * x2 * x2 * x2;
            T += s.neckScale * m0 / den;
            dT += -s.neckScale * m0 * (200.0 * x + 6.0 * 0.3 * 1000000.0 * x5) / (den * den);
        }
    }

    double compute(const vector<Vec3>& pos, const Vec3* box, vector<Vec3>& forces, bool includeForces,
                   bool includeEnergy) override {
        const int n = s.numParticles;
        const bool cutoff = s.method != FastGBForce::NoCutoff;
        const bool periodic = s.method == FastGBForce::CutoffPeriodic;
        const double rc = s.cutoff;
        auto outside = [&](double r) { return cutoff && (s.cutInclusive ? r > rc : r >= rc); };
        auto delta = [&](int i, int j, Vec3& d) {  // d = pos[j] - pos[i], minimum image like ReferenceForce
            d = pos[j] - pos[i];
            if (periodic)
                for (int k = 2; k >= 0; k--)
                    d -= box[k] * floor(d[k] / box[k][k] + 0.5);
            return sqrt(d.dot(d));
        };
        // Pass A: Born integrals (both directions, excluded pairs included).
        vector<double> I(n, 0.0);
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++) {
                Vec3 d;
                double r = delta(i, j, d);
                if (outside(r))
                    continue;
                double T, dT;
                pairI(i, j, r, T, dT);
                I[i] += T;
                pairI(j, i, r, T, dT);
                I[j] += T;
            }
        // Born radii, single-particle energies and dE/dB.
        vector<double> B(n), dBdI(n), dEdB(n, 0.0);
        double energy = 0.0;
        const double epsIn = 1.0 / s.soluteDielectric, epsOutInv = 1.0 / s.solventDielectric;
        for (int i = 0; i < n; i++) {
            const double orr = s.offsetRadius[i], radius = orr + s.offset, psi = I[i] * orr;
            const double u = s.alpha[i] * psi - s.beta[i] * psi * psi + s.gamma[i] * psi * psi * psi;
            const double th = tanh(u);
            const double Bi = 1.0 / (1.0 / orr - th / radius);
            B[i] = Bi;
            dBdI[i] = Bi * Bi * (1.0 - th * th) * (s.alpha[i] - 2.0 * s.beta[i] * psi + 3.0 * s.gamma[i] * psi * psi)
                      * orr / radius;
            const double q2 = s.charge[i] * s.charge[i];
            const double ek = s.kappa > 0 ? exp(-s.kappa * Bi) : 1.0;
            const double g = epsIn - ek * epsOutInv;
            energy += -0.5 * s.gbConstant * g * q2 / Bi;
            dEdB[i] += -0.5 * s.gbConstant * q2 * (s.kappa * ek * epsOutInv / Bi - g / (Bi * Bi));
            if (s.useSA) {  // ReferenceObc's B > 0 guard needs no check: B > 0 whenever or > 0 (convert() checks)
                const double rb = radius / Bi, rb2 = rb * rb, rb6 = rb2 * rb2 * rb2;
                const double esa = s.saFactor * (radius + s.probeRadius) * (radius + s.probeRadius) * rb6;
                energy += esa;
                dEdB[i] += -6.0 * esa / Bi;
            }
        }
        // Pass B: pair energy, its explicit r-force and dE/dB.
        const double shift = cutoff ? s.pairShift : 0.0;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++) {
                Vec3 d;
                double r = delta(i, j, d);
                if (outside(r))
                    continue;
                const double P = B[i] * B[j], e = exp(-r * r / (4.0 * P));
                const double f = sqrt(r * r + P * e);
                const double ek = s.kappa > 0 ? exp(-s.kappa * f) : 1.0;
                const double g = epsIn - ek * epsOutInv;
                const double C = -s.gbConstant * s.charge[i] * s.charge[j];
                energy += C * g * (1.0 / f - shift);
                const double dEdf = C * (s.kappa * ek * epsOutInv * (1.0 / f - shift) - g / (f * f));
                const double dfdr = r * (1.0 - 0.25 * e) / f;
                const double common = e * (1.0 + r * r / (4.0 * P)) / (2.0 * f);
                dEdB[i] += dEdf * B[j] * common;
                dEdB[j] += dEdf * B[i] * common;
                if (includeForces && r > 0) {
                    Vec3 fr = d * (dEdf * dfdr / r);  // dE/dr * (pos_j - pos_i)/r = force on i
                    forces[i] += fr;
                    forces[j] -= fr;
                }
            }
        // Pass C: chain rule through the Born integrals.
        if (includeForces) {
            vector<double> dEdI(n);
            for (int i = 0; i < n; i++)
                dEdI[i] = dEdB[i] * dBdI[i];
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++) {
                    Vec3 d;
                    double r = delta(i, j, d);
                    if (outside(r))
                        continue;
                    double Tij, dTij, Tji, dTji;
                    pairI(i, j, r, Tij, dTij);
                    pairI(j, i, r, Tji, dTji);
                    Vec3 fr;
                    if (s.obc) {  // ReferenceObc images each direction itself: delta(j, i) == d at exactly half a box
                        Vec3 dji;
                        delta(j, i, dji);
                        fr = d * (dEdI[i] * dTij / r) - dji * (dEdI[j] * dTji / r);
                    }
                    else
                        fr = d * ((dEdI[i] * dTij + dEdI[j] * dTji) / r);
                    forces[i] += fr;
                    forces[j] -= fr;
                }
        }
        if (s.hasNB)
            energy += referenceNonbonded(s, pos, box, forces, includeForces, includePairs);
        return includeEnergy ? energy : 0.0;
    }

private:
    GBSetup s;
};

} // namespace

// NonbondedForce terms exactly as ReferenceLJCoulombIxn / ReferenceLJCoulomb14 compute them (O(N^2) pair loop when
// includePairs; the exceptions and the dispersion correction always). Returns the energy.
double FastGB::referenceNonbonded(const GBSetup& s, const vector<Vec3>& pos, const Vec3* box, vector<Vec3>& forces,
                                  bool includeForces, bool includePairs) {
    const int n = s.numParticles;
    const bool cutoff = s.method != FastGBForce::NoCutoff;
    const bool periodic = s.method == FastGBForce::CutoffPeriodic;
    const double rc2 = s.cutoff * s.cutoff;
    double energy = 0.0;
    if (includePairs) {
        vector<char> excl(n, 0);
        for (int i = 0; i < n; i++) {
            for (int j : s.exclusions[i])
                excl[j] = 1;
            for (int j = i + 1; j < n; j++) {
                if (excl[j])
                    continue;
                Vec3 d = pos[j] - pos[i];
                if (periodic)
                    for (int k = 2; k >= 0; k--)
                        d -= box[k] * floor(d[k] / box[k][k] + 0.5);
                const double r2 = d.dot(d);
                if (cutoff && r2 > rc2)  // the Reference neighbour list keeps r^2 <= rc^2
                    continue;
                const double inverseR = 1.0 / sqrt(r2);
                const double sig = s.nbHalfSigma[i] + s.nbHalfSigma[j];
                double sig2 = inverseR * sig;
                sig2 *= sig2;
                const double sig6 = sig2 * sig2 * sig2;
                const double eps = s.nbSqrtEps2[i] * s.nbSqrtEps2[j];
                const double qq = s.coulomb * s.nbCharge[i] * s.nbCharge[j];
                double dEdR = eps * (12.0 * sig6 - 6.0) * sig6;
                dEdR += cutoff ? qq * (inverseR - 2.0 * s.krf * r2) : qq * inverseR;
                dEdR *= inverseR * inverseR;
                energy += eps * (sig6 - 1.0) * sig6 + (cutoff ? qq * (inverseR + s.krf * r2 - s.crf) : qq * inverseR);
                if (includeForces) {  // Reference: forces[ii] += dEdR*(pos_ii - pos_jj)
                    forces[i] -= d * dEdR;
                    forces[j] += d * dEdR;
                }
            }
            for (int j : s.exclusions[i])
                excl[j] = 0;
        }
    }
    for (const GBSetup::Exception& e : s.nbExceptions) {
        Vec3 d = pos[e.j] - pos[e.i];
        if (s.exceptionsPeriodic)
            for (int k = 2; k >= 0; k--)
                d -= box[k] * floor(d[k] / box[k][k] + 0.5);
        const double inverseR = 1.0 / sqrt(d.dot(d));
        double sig2 = inverseR * e.sigma;
        sig2 *= sig2;
        const double sig6 = sig2 * sig2 * sig2;
        double dEdR = e.eps4 * (12.0 * sig6 - 6.0) * sig6;
        dEdR += s.coulomb * e.chargeProd * inverseR;
        dEdR *= inverseR * inverseR;
        energy += e.eps4 * (sig6 - 1.0) * sig6 + s.coulomb * e.chargeProd * inverseR;
        if (includeForces) {
            forces[e.i] -= d * dEdR;
            forces[e.j] += d * dEdR;
        }
    }
    if (periodic)
        energy += s.dispersionCoefficient / (box[0][0] * box[1][1] * box[2][2]);
    return energy;
}

std::unique_ptr<GBEngine> FastGB::makeReferenceEngine(const GBSetup& setup) {
    return std::unique_ptr<GBEngine>(new ReferenceGBEngine(setup));
}
