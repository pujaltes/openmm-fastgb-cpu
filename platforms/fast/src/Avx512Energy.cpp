// Energies in double: all pair terms (energyPass), nonbonded exceptions and the dispersion correction.
#include "Avx512Engine.h"
#include "Avx512Math.h"
#include <cmath>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

// Energy of all pair terms (GB pair + nonbonded pairs) in double, from double coordinates; only when energy is
// requested (MD steps don't). Decisions within a tiny band are taken exactly as the Reference platform does. Adds to
// the 8 lane sums `sum` (one thread's tile ranges in turn). blocks: pass A's row blocks with pairs (see bornPass).
template <bool PER, bool CUT, bool NB>
void Avx512GBEngine::energyPass(const Tile* t0, const Tile* t1, const uint8_t* blocks, double* sum) {
    const GBSetup& s = st.s;
    const double* __restrict X = sp.xd.data();
    const double* __restrict Y = sp.yd.data();
    const double* __restrict Z = sp.zd.data();
    const double* __restrict BB = Bpad.data();
    const double* __restrict QG = qd.data();
    const double* __restrict NQ = nbqd.data();
    const double* __restrict HS = nbhsd.data();
    const double* __restrict SE = nbsed.data();
    const uint16_t* valid = st.valid.data();
    const double rc = st.gbRc, rc2 = s.cutoff * s.cutoff;  // GB keeps r < rc, NB r^2 <= rc2
    const __m512d vrc2 = _mm512_set1_pd(rc2), band = _mm512_set1_pd(1e-12 * rc2), one = _mm512_set1_pd(1.0);
    const __m512d L0 = _mm512_set1_pd(sp.L[0]), L1 = _mm512_set1_pd(sp.L[1]), L2 = _mm512_set1_pd(sp.L[2]);
    const __m512d mkap = _mm512_set1_pd(-s.kappa), epsIn = _mm512_set1_pd(st.epsIn), epsOutInv = _mm512_set1_pd(st.epsOutInv);
    const __m512d mK = _mm512_set1_pd(-s.gbConstant), shift = _mm512_set1_pd(CUT ? s.pairShift : 0.0);
    const __m512d coulomb = _mm512_set1_pd(s.coulomb), krf = _mm512_set1_pd(s.krf), crf = _mm512_set1_pd(s.crf);
    const int R = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    __m512d acc = _mm512_loadu_pd(sum);
    for (const Tile* tp = t0; tp != t1; tp++) {
        const Tile& t = *tp;
        const int i0 = t.ci * CL, j0 = t.cj * CL;
        const bool self = t.ci == t.cj;
        const uint16_t* excl = NB ? exclRows(t.ci, t.cj) : nullptr;
        double sd[3];
        sp.tileShiftD(st, t.ci, t.cj, sd);
        for (int h = 0; h < 2; h++) {
            const int o = j0 + 8 * h;
            const __m512d xj = _mm512_add_pd(_mm512_load_pd(X + o), _mm512_set1_pd(sd[0]));
            const __m512d yj = _mm512_add_pd(_mm512_load_pd(Y + o), _mm512_set1_pd(sd[1]));
            const __m512d zj = _mm512_add_pd(_mm512_load_pd(Z + o), _mm512_set1_pd(sd[2]));
            const __m512d Bj = _mm512_load_pd(BB + o), qj = _mm512_load_pd(QG + o);
            const __m512d nqj = _mm512_load_pd(NQ + o), hsj = _mm512_load_pd(HS + o), sej = _mm512_load_pd(SE + o);
            const unsigned vj = (unsigned) (valid[t.cj] >> (8 * h)) & 0xFFu;
            for (int k = 0; k < CL; k++) {
                if (!(valid[t.ci] >> k & 1) || !(blocks[tp - t0] >> (k / ROWS) & 1))
                    continue;
                unsigned m0 = vj;
                if (self) {
                    const int lo = k + 1 - 8 * h;  // lanes l (in this half) with 8h + l > k
                    m0 &= lo <= 0 ? 0xFFu : lo >= 8 ? 0u : (0xFFu << lo) & 0xFFu;
                }
                if (!m0)
                    continue;
                const int i = i0 + k;
                __m512d dx = _mm512_sub_pd(xj, _mm512_set1_pd(X[i]));
                __m512d dy = _mm512_sub_pd(yj, _mm512_set1_pd(Y[i]));
                __m512d dz = _mm512_sub_pd(zj, _mm512_set1_pd(Z[i]));
                if (PER) {
                    dx = _mm512_fnmadd_pd(_mm512_roundscale_pd(_mm512_div_pd(dx, L0), R), L0, dx);
                    dy = _mm512_fnmadd_pd(_mm512_roundscale_pd(_mm512_div_pd(dy, L1), R), L1, dy);
                    dz = _mm512_fnmadd_pd(_mm512_roundscale_pd(_mm512_div_pd(dz, L2), R), L2, dz);
                }
                const __m512d r2 = _mm512_fmadd_pd(dx, dx, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dz, dz)));
                __mmask8 m = (__mmask8) m0, mnb = (__mmask8) m0;
                if (CUT) {
                    m = _mm512_mask_cmp_pd_mask(m, r2, vrc2, _CMP_LT_OQ);
                    mnb = _mm512_mask_cmp_pd_mask(mnb, r2, vrc2, _CMP_LE_OQ);
                    const __mmask8 b = _mm512_mask_cmp_pd_mask((__mmask8) m0, _mm512_abs_pd(_mm512_sub_pd(r2, vrc2)), band, _CMP_LE_OQ);
                    for (unsigned bb = b; bb; bb &= bb - 1) {
                        const int l = __builtin_ctz(bb), j = o + l;
                        const __mmask8 bit = (__mmask8) (1u << l);
                        m = sp.exact.r(i, j) < rc ? (__mmask8) (m | bit) : (__mmask8) (m & ~bit);
                        mnb = sp.exact.r2(i, j) <= rc2 ? (__mmask8) (mnb | bit) : (__mmask8) (mnb & ~bit);
                    }
                }
                if (NB && excl)
                    mnb &= (__mmask8) ~(excl[k] >> (8 * h));
                const __m512d r2s = _mm512_mask_blend_pd(m | mnb, one, r2);
                // GB pair energy -K q q (1/eps_in - e^{-kappa f}/eps_out)(1/f - shift)
                const __m512d Bi = _mm512_set1_pd(BB[i]), P = _mm512_mul_pd(Bi, Bj);
                const __m512d e = exp_pd(_mm512_max_pd(_mm512_div_pd(_mm512_mul_pd(r2s, _mm512_set1_pd(-0.25)), P), _mm512_set1_pd(-700.0)));
                const __m512d f = _mm512_sqrt_pd(_mm512_fmadd_pd(P, e, r2s));
                const __m512d g = s.kappa > 0 ? _mm512_fnmadd_pd(exp_pd(_mm512_mul_pd(mkap, f)), epsOutInv, epsIn)
                                              : _mm512_sub_pd(epsIn, epsOutInv);
                const __m512d egb = _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(mK, _mm512_set1_pd(QG[i])), qj),
                                                  _mm512_mul_pd(g, _mm512_sub_pd(_mm512_div_pd(one, f), shift)));
                acc = _mm512_mask_add_pd(acc, m, acc, egb);
                if (NB && mnb) {
                    const __m512d rinv = _mm512_div_pd(one, _mm512_sqrt_pd(r2s));
                    __m512d sig2 = _mm512_mul_pd(rinv, _mm512_add_pd(_mm512_set1_pd(HS[i]), hsj));
                    sig2 = _mm512_mul_pd(sig2, sig2);
                    const __m512d sig6 = _mm512_mul_pd(_mm512_mul_pd(sig2, sig2), sig2);
                    const __m512d eps = _mm512_mul_pd(_mm512_set1_pd(SE[i]), sej);
                    const __m512d qq = _mm512_mul_pd(_mm512_mul_pd(coulomb, _mm512_set1_pd(NQ[i])), nqj);
                    __m512d enb = _mm512_mul_pd(_mm512_mul_pd(eps, _mm512_sub_pd(sig6, one)), sig6);
                    enb = _mm512_fmadd_pd(qq, CUT ? _mm512_sub_pd(_mm512_fmadd_pd(krf, r2s, rinv), crf) : rinv, enb);
                    acc = _mm512_mask_add_pd(acc, mnb, acc, enb);
                }
            }
        }
    }
    _mm512_storeu_pd(sum, acc);
}

// Exceptions [p.x0, p.x1) (AVX-512 double for OBC, scalar double for GBneck2 bitwise) and dispersion correction.
double Avx512GBEngine::exceptionsAndDispersion(Part& p, bool includeForces, bool dispersion) {
    const GBSetup& s = st.s;
    const vector<Vec3>& pos = *sp.exact.pos;
    const Vec3* box = sp.exact.box;
    double energy = 0;
    if (!s.neck && p.x1 > p.x0) {
        const double* P = reinterpret_cast<const double*>(pos.data());
        const __m512d one = _mm512_set1_pd(1.0), half = _mm512_set1_pd(0.5);
        const __m512d twelve = _mm512_set1_pd(12.0), six = _mm512_set1_pd(6.0);
        const __m512d L[3] = {_mm512_set1_pd(sp.L[0]), _mm512_set1_pd(sp.L[1]), _mm512_set1_pd(sp.L[2])};
        const __m512d iL[3] = {_mm512_set1_pd(1.0 / sp.L[0]), _mm512_set1_pd(1.0 / sp.L[1]), _mm512_set1_pd(1.0 / sp.L[2])};
        const bool perEx = s.exceptionsPeriodic;
        const bool useGath = !isIcx;
        __m512d esum = _mm512_setzero_pd();
        for (int x = p.x0; x < p.x1; x += 8) {
            const int cnt = std::min(8, p.x1 - x);
            const __mmask8 vm = (__mmask8) ((1u << cnt) - 1);
            const __m256i vi = _mm256_maskz_loadu_epi32(vm, nbxI.data() + x);
            const __m256i vj = _mm256_maskz_loadu_epi32(vm, nbxJ.data() + x);
            __m512d xi, yi, zi, xj, yj, zj;
            if (useGath) {
                const __m256i ti = _mm256_mullo_epi32(vi, _mm256_set1_epi32(3));
                const __m256i tj = _mm256_mullo_epi32(vj, _mm256_set1_epi32(3));
                xi = _mm512_i32gather_pd(ti, P, 8);
                yi = _mm512_i32gather_pd(ti, P + 1, 8);
                zi = _mm512_i32gather_pd(ti, P + 2, 8);
                xj = _mm512_i32gather_pd(tj, P, 8);
                yj = _mm512_i32gather_pd(tj, P + 1, 8);
                zj = _mm512_i32gather_pd(tj, P + 2, 8);
            }
            else {
                alignas(32) int32_t ia[8], ja[8];
                _mm256_store_si256((__m256i*) ia, vi);
                _mm256_store_si256((__m256i*) ja, vj);
                load3x8<3>(P, ia, xi, yi, zi);
                load3x8<3>(P, ja, xj, yj, zj);
            }
            __m512d d[3] = {_mm512_sub_pd(xj, xi), _mm512_sub_pd(yj, yi), _mm512_sub_pd(zj, zi)};
            if (perEx)
                minimumImage(d, L, iL);
            const __m512d r2 = _mm512_fmadd_pd(d[2], d[2], _mm512_fmadd_pd(d[1], d[1], _mm512_mul_pd(d[0], d[0])));
            const __m512d r2s = _mm512_mask_blend_pd(vm, one, r2);
            // 1/sqrt(r2) in double: rsqrt14 + 2 Newton steps (~1 ulp, no vsqrtpd/vdivpd)
            __m512d ir = _mm512_rsqrt14_pd(r2s);
            for (int it = 0; it < 2; it++) {
                const __m512d e = _mm512_fnmadd_pd(_mm512_mul_pd(r2s, ir), ir, one);
                ir = _mm512_fmadd_pd(_mm512_mul_pd(half, ir), e, ir);
            }
            const __m512d sig = _mm512_maskz_loadu_pd(vm, nbxSig.data() + x);
            const __m512d eps4 = _mm512_maskz_loadu_pd(vm, nbxEps4.data() + x);
            const __m512d cqq = _mm512_maskz_loadu_pd(vm, nbxCQQ.data() + x);
            const __m512d s1 = _mm512_mul_pd(ir, sig), s2 = _mm512_mul_pd(s1, s1);
            const __m512d s6 = _mm512_mul_pd(_mm512_mul_pd(s2, s2), s2);
            const __m512d coul = _mm512_mul_pd(cqq, ir);
            const __m512d ev = _mm512_fmadd_pd(_mm512_mul_pd(eps4, _mm512_sub_pd(s6, one)), s6, coul);
            esum = _mm512_mask_add_pd(esum, vm, esum, ev);
            if (includeForces) {
                const __m512d ir2 = _mm512_mul_pd(ir, ir);
                const __m512d dEdR = _mm512_mul_pd(_mm512_fmadd_pd(_mm512_mul_pd(eps4, _mm512_fmsub_pd(twelve, s6, six)), s6, coul), ir2);
                alignas(64) double fx8[8], fy8[8], fz8[8];
                _mm512_store_pd(fx8, _mm512_mul_pd(d[0], dEdR));
                _mm512_store_pd(fy8, _mm512_mul_pd(d[1], dEdR));
                _mm512_store_pd(fz8, _mm512_mul_pd(d[2], dEdR));
                for (int l = 0; l < cnt; l++) {
                    const int i = nbxI[x + l], j = nbxJ[x + l];
                    p.fx[i] -= fx8[l]; p.fy[i] -= fy8[l]; p.fz[i] -= fz8[l];
                    p.fx[j] += fx8[l]; p.fy[j] += fy8[l]; p.fz[j] += fz8[l];
                }
            }
        }
        energy = _mm512_reduce_add_pd(esum);
    }
    else {
        for (int x = p.x0; x < p.x1; x++) {
            const GBSetup::Exception& e = s.nbExceptions[x];
            Vec3 d = pos[e.j] - pos[e.i];
            if (s.exceptionsPeriodic)
                for (int k = 2; k >= 0; k--)
                    d -= box[k] * floor(d[k] / box[k][k] + 0.5);
            const double inverseR = 1.0 / sqrt(d.dot(d));
            double sig2 = inverseR * e.sigma;
            sig2 *= sig2;
            const double sig6 = sig2 * sig2 * sig2;
            const double dEdR = (e.eps4 * (12.0 * sig6 - 6.0) * sig6 + s.coulomb * e.chargeProd * inverseR) * inverseR * inverseR;
            energy += e.eps4 * (sig6 - 1.0) * sig6 + s.coulomb * e.chargeProd * inverseR;
            if (includeForces) {
                p.fx[e.i] -= d[0] * dEdR;
                p.fy[e.i] -= d[1] * dEdR;
                p.fz[e.i] -= d[2] * dEdR;
                p.fx[e.j] += d[0] * dEdR;
                p.fy[e.j] += d[1] * dEdR;
                p.fz[e.j] += d[2] * dEdR;
            }
        }
    }
    if (dispersion && st.periodic)
        energy += s.dispersionCoefficient / (box[0][0] * box[1][1] * box[2][2]);
    return energy;
}

#define INSTANTIATE(PER, CUT) \
    template void Avx512GBEngine::energyPass<PER, CUT, false>(const Tile*, const Tile*, const uint8_t*, double*); \
    template void Avx512GBEngine::energyPass<PER, CUT, true>(const Tile*, const Tile*, const uint8_t*, double*);
FASTGB_GEOMETRIES(INSTANTIATE)
