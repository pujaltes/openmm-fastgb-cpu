// FastBondedForce kernel for the Reference and CPU platforms: bonds, angles and torsions in double precision with
// the Reference platform's formulas and force conventions; torsions grouped by quartet, cos(n phi - delta) by
// recursion from cos(phi), sin(phi) (sin phi = (v1.c2)|v2|/(|c1||c2|) carries OpenMM's sign convention exactly).
#include "BondedKernel.h"
#include "BondedData.h"
#include "FastGBKernels.h"
#include "FastBondedForce.h"
#include "mt/Pool.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/reference/ReferencePlatform.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <cstdlib>
#include <tuple>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

namespace {

inline void cross(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}
inline double dot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

class RefCalcFastBondedForceKernel : public CalcFastBondedForceKernel {
public:
    RefCalcFastBondedForceKernel(string name, const Platform& platform) : CalcFastBondedForceKernel(name, platform) {}

    void initialize(const System& system, const FastBondedForce& force) override {
        for (int i = 0; i < force.getNumBonds(); i++) {
            FastBondedForce::Bond b;
            force.getBondParameters(i, b.p1, b.p2, b.length, b.k);
            bonds.push_back(b);
        }
        for (int i = 0; i < force.getNumAngles(); i++) {
            FastBondedForce::Angle a;
            force.getAngleParameters(i, a.p1, a.p2, a.p3, a.angle, a.k);
            angles.push_back(a);
        }
        map<tuple<int, int, int, int>, int> index;
        for (int i = 0; i < force.getNumTorsions(); i++) {
            int p1, p2, p3, p4, n;
            double phase, k;
            force.getTorsionParameters(i, p1, p2, p3, p4, n, phase, k);
            if (n < 1 || n > 32)
                throw OpenMMException("FastBondedForce: torsion periodicity must be in 1..32");
            auto key = make_tuple(p1, p2, p3, p4);
            auto it = index.find(key);
            if (it == index.end()) {
                index[key] = (int) quartets.size();
                quartets.push_back({p1, p2, p3, p4, {}});
                it = index.find(key);
            }
            quartets[it->second].terms.push_back({k, cos(phase), sin(phase), n});
            maxN = max(maxN, n);
        }
        __builtin_cpu_init();
        useAvx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")
                    && __builtin_cpu_supports("avx512vl") && !getenv("FASTGB_BONDED_SCALAR");
        if (useAvx512) {
            BondedData& b = bd;
            const int n = system.getNumParticles();
            b.threads = mt::threads();
            b.P4.assign(4 * (n + 1), 0.0);
            b.F4.assign(4 * (n + 1), 0.0);
            b.nAngles = (int) angles.size();
            const size_t na = (angles.size() + BONDED_STEP - 1) / BONDED_STEP * BONDED_STEP;
            b.aA.assign(na, n); b.aB.assign(na, n); b.aC.assign(na, n);
            b.aTheta0.assign(na, 0.0); b.aK.assign(na, 0.0);
            for (size_t i = 0; i < angles.size(); i++) {
                b.aA[i] = angles[i].p1; b.aB[i] = angles[i].p2; b.aC[i] = angles[i].p3;
                b.aTheta0[i] = angles[i].angle; b.aK[i] = angles[i].k;
            }
            b.nQuartets = (int) quartets.size();
            b.maxM = maxN;
            const size_t nq = (quartets.size() + BONDED_STEP - 1) / BONDED_STEP * BONDED_STEP;
            b.tA.assign(nq, n); b.tB.assign(nq, n); b.tC.assign(nq, n); b.tD.assign(nq, n);
            b.tC0.assign(nq, 0.0);
            b.tAm.assign(maxN, AVec<double>(nq, 0.0));
            b.tBm.assign(maxN, AVec<double>(nq, 0.0));
            for (size_t q = 0; q < quartets.size(); q++) {
                const Quartet& Q = quartets[q];
                b.tA[q] = Q.a; b.tB[q] = Q.b; b.tC[q] = Q.c; b.tD[q] = Q.d;
                for (const Term& t : Q.terms) {
                    b.tC0[q] += t.k;
                    b.tAm[t.n - 1][q] += t.k * t.cosd;
                    b.tBm[t.n - 1][q] += t.k * t.sind;
                }
            }
        }
    }

    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override {
        ReferencePlatform::PlatformData& data = *static_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
        const vector<Vec3>& pos = *data.positions;
        vector<Vec3>& F = *data.forces;
        double energy = 0.0;
        // Bonds (ReferenceHarmonicBondIxn): d = r_B - r_A; F_A += k (r - r0)/r d
        for (const auto& b : bonds) {
            const Vec3 d = pos[b.p2] - pos[b.p1];
            const double r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            const double dr = r - b.length;
            const double dEdR = r > 0.0 ? b.k * dr / r : 0.0;
            F[b.p1] += d * dEdR;
            F[b.p2] -= d * dEdR;
            energy += 0.5 * b.k * dr * dr;
        }
        if (useAvx512)
            return (includeEnergy ? energy : 0.0) + (includeEnergy ? 1.0 : 0.0) * bondedAvx512(bd, pos, F);
        // Angles (ReferenceAngleBondIxn): d0 = r_B - r_A, d1 = r_B - r_C
        for (const auto& a : angles) {
            const Vec3 e0 = pos[a.p2] - pos[a.p1], e1 = pos[a.p2] - pos[a.p3];
            const double d0[3] = {e0[0], e0[1], e0[2]}, d1[3] = {e1[0], e1[1], e1[2]};
            double p[3];
            cross(d0, d1, p);
            double rp = sqrt(dot(p, p));
            if (rp < 1.0e-06)
                rp = 1.0e-06;
            const double r0 = dot(d0, d0), r1 = dot(d1, d1);
            const double cosine = dot(d0, d1) / sqrt(r0 * r1);
            const double angle = cosine >= 1.0 ? 0.0 : cosine <= -1.0 ? M_PI : acos(cosine);
            const double delta = angle - a.angle;
            const double dEdR = a.k * delta;
            energy += 0.5 * a.k * delta * delta;
            const double termA = dEdR / (r0 * rp), termC = -dEdR / (r1 * rp);
            double c0[3], c2[3];
            cross(d0, p, c0);
            cross(d1, p, c2);
            for (int k = 0; k < 3; k++) {
                const double f0 = c0[k] * termA, f2 = c2[k] * termC;
                F[a.p1][k] += f0;
                F[a.p2][k] -= f0 + f2;
                F[a.p3][k] += f2;
            }
        }
        // Torsions (ReferenceProperDihedralBond): v1 = r_A - r_B, v2 = r_C - r_B, v3 = r_C - r_D
        double cn[33], sn[33];
        for (const auto& q : quartets) {
            const Vec3 e1 = pos[q.a] - pos[q.b], e2 = pos[q.c] - pos[q.b], e3 = pos[q.c] - pos[q.d];
            const double v1[3] = {e1[0], e1[1], e1[2]}, v2[3] = {e2[0], e2[1], e2[2]}, v3[3] = {e3[0], e3[1], e3[2]};
            double c1[3], c2[3];
            cross(v1, v2, c1);
            cross(v2, v3, c2);
            const double n1 = dot(c1, c1), n2 = dot(c2, c2), b2 = dot(v2, v2), b = sqrt(b2);
            const double inv = 1.0 / sqrt(n1 * n2);
            const double cosp = dot(c1, c2) * inv, sinp = dot(v1, c2) * b * inv;
            int nmax = 0;
            for (const auto& t : q.terms)
                nmax = max(nmax, t.n);
            cn[1] = cosp;
            sn[1] = sinp;
            for (int m = 2; m <= nmax; m++) {
                cn[m] = cn[m - 1] * cosp - sn[m - 1] * sinp;
                sn[m] = sn[m - 1] * cosp + cn[m - 1] * sinp;
            }
            double dEdAngle = 0.0;
            for (const auto& t : q.terms) {
                const double cosT = cn[t.n] * t.cosd + sn[t.n] * t.sind;  // cos(n phi - delta)
                const double sinT = sn[t.n] * t.cosd - cn[t.n] * t.sind;  // sin(n phi - delta)
                energy += t.k * (1.0 + cosT);
                dEdAngle -= t.k * t.n * sinT;
            }
            const double ff0 = (-dEdAngle * b) / n1, ff3 = (dEdAngle * b) / n2;
            const double ff1 = dot(v1, v2) / b2, ff2 = dot(v3, v2) / b2;
            for (int k = 0; k < 3; k++) {
                const double f0 = ff0 * c1[k], f3 = ff3 * c2[k];
                const double s = ff1 * f0 - ff2 * f3;
                F[q.a][k] += f0;
                F[q.b][k] -= f0 - s;
                F[q.c][k] -= f3 + s;
                F[q.d][k] += f3;
            }
        }
        return includeEnergy ? energy : 0.0;
    }

private:
    struct Term { double k, cosd, sind; int n; };
    struct Quartet { int a, b, c, d; vector<Term> terms; };
    vector<FastBondedForce::Bond> bonds;
    vector<FastBondedForce::Angle> angles;
    vector<Quartet> quartets;
    int maxN = 1;
    bool useAvx512 = false;
    BondedData bd;
};

} // namespace

KernelImpl* FastGB::createBondedKernel(string name, const Platform& platform) {
    return new RefCalcFastBondedForceKernel(name, platform);
}
