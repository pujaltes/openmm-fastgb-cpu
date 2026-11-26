// impl="scalar": the fast algorithm in plain float C++: same clusters, tiles, series and
// exact decisions as the AVX-512 engine, float pair maths, double accumulation. Validates the numerics; portable fallback.
#include "FastCommon.h"
#include "FastGBForce.h"
#include "openmm/OpenMMException.h"
#include <cmath>
#include <cstdlib>
#include <cstring>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

namespace {

inline float horner(const float* c, float u) {
    float p = c[8];
    for (int k = 7; k >= 0; k--)
        p = fmaf(p, u, c[k]);
    return p;
}

class ScalarGBEngine : public GBEngine {
public:
    explicit ScalarGBEngine(const GBSetup& s) {
        st.init(s, 1);
        const char* d = getenv("FASTGB_DEBUG");  // diagnostics: "exactI" = all Born terms in double, "dpair" = pass B in double
        dbgExactI = d && strstr(d, "exactI");
        dbgDoublePair = d && strstr(d, "dpair");
        dbgDoubleNeck = d && strstr(d, "dneck");
    }
    bool dbgExactI = false, dbgDoublePair = false, dbgDoubleNeck = false;

    // Distance of pair (i, j) in float from cluster-relative coordinates; returns false if outside the cutoff.
    // Decisions within the band around rc are redone exactly as the Reference platform does.
    inline bool pairGeometry(const Tile& t, int i, int j, float& dx, float& dy, float& dz, float& r2) const {
        dx = (sp.xf[j] + t.sx) - sp.xf[i];
        dy = (sp.yf[j] + t.sy) - sp.yf[i];
        dz = (sp.zf[j] + t.sz) - sp.zf[i];
        if (st.periodic) {
            dx -= sp.Lf[0] * nearbyintf(dx * sp.invLf[0]);
            dy -= sp.Lf[1] * nearbyintf(dy * sp.invLf[1]);
            dz -= sp.Lf[2] * nearbyintf(dz * sp.invLf[2]);
        }
        r2 = dx * dx + dy * dy + dz * dz;
        if (!st.cutoff)
            return true;
        if (fabsf(r2 - st.rc2) <= st.bandR2)
            return sp.exact.r(i, j) < st.s.cutoff;
        return r2 < st.rc2;
    }

    inline bool neckOn(int i, int j, float r) const {
        const float thr = st.rad[i] + st.rad[j] + st.neckCut;
        if (fabsf(r - thr) <= 1e-5f * thr)
            return sp.exact.neckOn(i, j, st.s.offsetRadius[i], st.s.offsetRadius[j], st.s.offset, st.s.neckCut);
        return r <= thr;
    }

    inline void neck(int a, int b, float r, float& T, float& dT) const {  // descreening of a by b
        const int k = st.ri[a] + st.riStride[b];
        const float m0 = st.m0[k], x = r - st.d0[k], x2 = x * x, x4 = x2 * x2;
        const float den = 1.0f + 100.0f * x2 + 300000.0f * x4 * x2;
        const float inv = 1.0f / den;
        T = st.neckScale * m0 * inv;
        dT = -st.neckScale * m0 * (200.0f * x + 1800000.0f * x4 * x) * inv * inv;
    }

    inline bool seriesOK(float r, float rinv, int a, int b) const {  // a descreened by b
        const float t = st.sr[b] * rinv;
        return r >= st.orr[a] + st.absSr[b] && t * t <= SERIES_UMAX;
    }

    // Born-integral terms T(a<-b) and T(b<-a) and their r-derivatives.
    inline void terms(int i, int j, float r, float rinv, bool deriv, float& Tij, float& Tji, float& dTij,
                      float& dTji) const {
        if (!dbgExactI && seriesOK(r, rinv, i, j) && seriesOK(r, rinv, j, i)) {
            float t = st.sr[j] * rinv, u = t * t;
            Tij = t * u * rinv * horner(SERIES_P, u);
            dTij = deriv ? -t * u * rinv * rinv * horner(SERIES_Q, u) : 0.0f;
            t = st.sr[i] * rinv;
            u = t * t;
            Tji = t * u * rinv * horner(SERIES_P, u);
            dTji = deriv ? -t * u * rinv * rinv * horner(SERIES_Q, u) : 0.0f;
        }
        else {  // close pair: closed form in double from the exact distance
            const double rd = sp.exact.r(i, j);
            double T, dT;
            ExactGeometry::ivdw(rd, st.s.offsetRadius[i], st.s.scaledRadius[j], T, dT);
            Tij = (float) T;
            dTij = (float) dT;
            ExactGeometry::ivdw(rd, st.s.offsetRadius[j], st.s.scaledRadius[i], T, dT);
            Tji = (float) T;
            dTji = (float) dT;
        }
        if (neckOn(i, j, r) && dbgDoubleNeck) {
            const double rd = sp.exact.r(i, j);
            for (int dir = 0; dir < 2; dir++) {
                const int a = dir ? j : i, b = dir ? i : j;
                const int kk = st.s.radiusIndex[a] + st.s.numRadii * st.s.radiusIndex[b];
                const double m0 = st.s.m0[kk], x = rd - st.s.d0[kk], x2 = x * x;
                const double den = 1.0 + 100.0 * x2 + 0.3 * 1000000.0 * x2 * x2 * x2;
                (dir ? Tji : Tij) += (float) (st.s.neckScale * m0 / den);
                (dir ? dTji : dTij) += (float) (-st.s.neckScale * m0 * (200.0 * x + 1800000.0 * x2 * x2 * x) / (den * den));
            }
        }
        else if (neckOn(i, j, r)) {
            float T, dT;
            neck(i, j, r, T, dT);
            Tij += T;
            dTij += dT;
            neck(j, i, r, T, dT);
            Tji += T;
            dTji += dT;
        }
    }

    template <class F>
    void forPairs(F&& f) {  // f(tile, i, j, k, l, dx, dy, dz, r2)
        for (const Tile& t : sp.tiles) {
            const bool self = t.ci == t.cj;
            for (int k = 0; k < CL; k++) {
                const int i = t.ci * CL + k;
                if (!(st.valid[t.ci] >> k & 1))
                    continue;
                for (int l = self ? k + 1 : 0; l < CL; l++) {
                    const int j = t.cj * CL + l;
                    if (!(st.valid[t.cj] >> l & 1))
                        continue;
                    float dx, dy, dz, r2;
                    if (pairGeometry(t, i, j, dx, dy, dz, r2))
                        f(t, i, j, k, l, dx, dy, dz, r2);
                }
            }
        }
    }

    double compute(const vector<Vec3>& pos, const Vec3* box, vector<Vec3>& forces, bool includeForces,
                   bool includeEnergy) override {
        const int n = st.n;
        const GBSetup& s = st.s;
        sp.prepare(st, pos, box);
        // Pass A: Born integrals (float pair terms, double accumulation).
        vector<double> I(n, 0.0);
        forPairs([&](const Tile& t, int i, int j, int k, int l, float, float, float, float r2) {
            const float rinv = 1.0f / sqrtf(r2), r = r2 * rinv;
            float Tij, Tji, d1, d2;
            terms(i, j, r, rinv, false, Tij, Tji, d1, d2);
            I[i] += Tij;
            I[j] += Tji;
        });
        // Per atom (double): Born radii, self + SA energies, dE/dB.
        vector<double> B(n), dBdI(n), dEdB(n, 0.0);
        AVec<float> Bf(st.npad, 1.0f);
        double energy = 0.0;
        for (int i = 0; i < n; i++) {
            const double orr = s.offsetRadius[i], radius = orr + s.offset, psi = I[i] * orr;
            const double u = s.alpha[i] * psi - s.beta[i] * psi * psi + s.gamma[i] * psi * psi * psi;
            const double th = tanh(u);
            const double Bi = 1.0 / (1.0 / orr - th / radius);
            B[i] = Bi;
            Bf[i] = (float) Bi;
            dBdI[i] = Bi * Bi * (1.0 - th * th) * (s.alpha[i] - 2.0 * s.beta[i] * psi + 3.0 * s.gamma[i] * psi * psi)
                      * orr / radius;
            const double q2 = s.charge[i] * s.charge[i];
            const double ek = s.kappa > 0 ? exp(-s.kappa * Bi) : 1.0;
            const double g = st.epsIn - ek * st.epsOutInv;
            energy += -0.5 * s.gbConstant * g * q2 / Bi;
            dEdB[i] += -0.5 * s.gbConstant * q2 * (s.kappa * ek * st.epsOutInv / Bi - g / (Bi * Bi));
            if (s.useSA) {
                const double rb = radius / Bi, rb2 = rb * rb, rb6 = rb2 * rb2 * rb2;
                const double esa = s.saFactor * (radius + s.probeRadius) * (radius + s.probeRadius) * rb6;
                energy += esa;
                dEdB[i] += -6.0 * esa / Bi;
            }
        }
        // Pass B: pair energy, explicit forces, dE/dB.
        vector<double> fx(n, 0.0), fy(n, 0.0), fz(n, 0.0);
        {
            const float K = (float) s.gbConstant, kappa = (float) s.kappa, epsIn = (float) st.epsIn;
            const float epsOutInv = (float) st.epsOutInv, shift = st.cutoff ? (float) s.pairShift : 0.0f;
            const bool salt = s.kappa > 0;
            double eacc = 0, eS1 = 0, eS2 = 0;
            forPairs([&](const Tile& t, int i, int j, int k, int l, float dx, float dy, float dz, float r2) {
                if (dbgDoublePair) {
                    const double rd = sp.exact.r(i, j), Bi = B[i], Bj = B[j], P = Bi * Bj, e = exp(-rd * rd / (4.0 * P));
                    const double f = sqrt(rd * rd + P * e), ekd = salt ? exp(-s.kappa * f) : 1.0;
                    const double gd = st.epsIn - ekd * st.epsOutInv, Cd = -s.gbConstant * s.charge[i] * s.charge[j];
                    const double sh = st.cutoff ? s.pairShift : 0.0;
                    eacc += Cd * gd * (1.0 / f - sh);
                    const double dEdf = Cd * (s.kappa * ekd * st.epsOutInv * (1.0 / f - sh) - gd / (f * f));
                    const double common = e * (1.0 + rd * rd / (4.0 * P)) / (2.0 * f);
                    dEdB[i] += dEdf * Bj * common;
                    dEdB[j] += dEdf * Bi * common;
                    const double fr = dEdf * (1.0 - 0.25 * e) / f;
                    fx[i] += fr * dx; fy[i] += fr * dy; fz[i] += fr * dz;
                    fx[j] -= fr * dx; fy[j] -= fr * dy; fz[j] -= fr * dz;
                    return;
                }
                const float rinv = 1.0f / sqrtf(r2);
                const float Bi = Bf[i], Bj = Bf[j], P = Bi * Bj;
                const float e = expf(-0.25f * r2 / P);
                const float f2 = r2 + P * e, finv = 1.0f / sqrtf(f2);
                const float ek = salt ? expf(-kappa * (f2 * finv)) : 1.0f;
                const float g = epsIn - ek * epsOutInv;
                const float C = -K * st.q[i] * st.q[j];
                // energy: exact charge product and constants applied in double at the end (no systematic bias)
                const double qqfs = s.charge[i] * s.charge[j] * (double) (finv - shift);
                eS1 += qqfs;
                eS2 += qqfs * ek;
                const float dEdf = C * (kappa * ek * epsOutInv * (finv - shift) - g * finv * finv);
                const float dfdr = r2 * rinv * (1.0f - 0.25f * e) * finv;
                const float common = e * (1.0f + 0.25f * r2 / P) * finv * 0.5f;
                dEdB[i] += dEdf * Bj * common;
                dEdB[j] += dEdf * Bi * common;
                const float fr = dEdf * dfdr * rinv;
                fx[i] += fr * dx;
                fy[i] += fr * dy;
                fz[i] += fr * dz;
                fx[j] -= fr * dx;
                fy[j] -= fr * dy;
                fz[j] -= fr * dz;
            });
            energy += eacc - s.gbConstant * (st.epsIn * eS1 - st.epsOutInv * eS2);
        }
        // Pass C: chain rule through the Born integrals.
        if (includeForces) {
            vector<float> dEdI(n);
            for (int i = 0; i < n; i++)
                dEdI[i] = (float) (dEdB[i] * dBdI[i]);
            forPairs([&](const Tile& t, int i, int j, int k, int l, float dx, float dy, float dz, float r2) {
                const float rinv = 1.0f / sqrtf(r2), r = r2 * rinv;
                float Tij, Tji, dTij, dTji;
                terms(i, j, r, rinv, true, Tij, Tji, dTij, dTji);
                const float fr = (dEdI[i] * dTij + dEdI[j] * dTji) * rinv;
                fx[i] += fr * dx;
                fy[i] += fr * dy;
                fz[i] += fr * dz;
                fx[j] -= fr * dx;
                fy[j] -= fr * dy;
                fz[j] -= fr * dz;
            });
            for (int i = 0; i < n; i++)
                forces[i] += Vec3(fx[i], fy[i], fz[i]);
        }
        if (s.hasNB)  // portable fallback: the nonbonded part in double, O(N^2)
            energy += referenceNonbonded(s, pos, box, forces, includeForces, true);
        return includeEnergy ? energy : 0.0;
    }

private:
    FastStatic st;
    FastStep sp;
};

} // namespace

std::unique_ptr<GBEngine> FastGB::makeScalarEngine(const GBSetup& setup) {
    if (setup.obc)
        throw OpenMMException("FastGBForce: impl='scalar' does not support GBSAOBCForce semantics (use 'reference')");
    return std::unique_ptr<GBEngine>(new ScalarGBEngine(setup));
}
