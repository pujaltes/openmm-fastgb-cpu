// Pass B: GB pair energy derivatives (explicit force, dE/dB), with the fused nonbonded pairs (see Avx512Engine.h).
#include "Avx512Engine.h"
#include "Avx512Math.h"

using namespace FastGB;
using namespace OpenMM;
using namespace std;

// cache, masks, blocks: pass A's 1/r, pair masks and row blocks with pairs of these tiles (see bornPass). The forces
// are left to pass C: per row, the radial factor (force on i = factor * (r_j - r_i)) goes to the cache after the 1/r.
template <bool PER, bool CUT, bool NB, bool SALT>
void Avx512GBEngine::pairPass(Part& p, const Tile* t0, const Tile* t1, float* cache, const uint16_t* masks,
                              const uint8_t* blocks) {
    const PassConsts c = passConsts(st, sp);
    const float* __restrict X = sp.xf.data();
    const float* __restrict Y = sp.yf.data();
    const float* __restrict Z = sp.zf.data();
    const float* __restrict BF = Bf.data();
    const float* __restrict IBF = invBf.data();
    const float* __restrict KQp = KQ.data();
    const float* __restrict KQgp = KQg.data();
    const float* __restrict Q = st.q.data();
    const float* __restrict CQ = nbCQ.data();
    const float* __restrict NQ = nbQ.data();
    const float* __restrict HS = nbHS.data();
    const float* __restrict SE = nbSE.data();
    double* __restrict DEDB = p.dEdB.data();
    const GBSetup& s = st.s;
    const __m512 kap = set1((float) s.kappa), epsIn = set1((float) st.epsIn), epsOutInv = set1((float) st.epsOutInv);
    const __m512 kapEps = set1((float) (s.kappa * st.epsOutInv));
    const __m512 shift = set1(CUT ? (float) s.pairShift : 0.0f);
    const __m512 one = set1(1.0f), zero = _mm512_setzero_ps(), quarter = set1(0.25f), half = set1(0.5f);
    const __m512 expMin = set1(-87.0f);
    const __m512 krf2 = set1((float) (2.0 * s.krf)), twelve = set1(12.0f), six = set1(6.0f);
    double* const iOut[1] = {DEDB};
    RowSums<1> is(iOut);
    for (const Tile* tp = t0; tp != t1; tp++) {
        const Tile& t = *tp;
        is.tile(t.ci);
        const int i0 = t.ci * CL, j0 = t.cj * CL;
        const __m512 xj = _mm512_add_ps(_mm512_load_ps(X + j0), set1(t.sx));
        const __m512 yj = _mm512_add_ps(_mm512_load_ps(Y + j0), set1(t.sy));
        const __m512 zj = _mm512_add_ps(_mm512_load_ps(Z + j0), set1(t.sz));
        const __m512 Bj = _mm512_load_ps(BF + j0), iBj = _mm512_load_ps(IBF + j0), qj = _mm512_load_ps(Q + j0);
        const __m512 nqj = NB ? _mm512_load_ps(NQ + j0) : zero, hsj = NB ? _mm512_load_ps(HS + j0) : zero;
        const __m512 sej = NB ? _mm512_load_ps(SE + j0) : zero;
        const uint16_t* const tm = masks + (tp - t0) * 3 * CL;
        float* const tc = cache + (tp - t0) * CL * CL;
        __m512 accB = zero;
        for (int k0 = 0; k0 < CL; k0 += ROWS) {  // each block below runs over all ROWS rows (see ROWS)
            if (!(blocks[tp - t0] >> (k0 / ROWS) & 1))
                continue;
            __m512 dx[ROWS], dy[ROWS], dz[ROWS], r2[ROWS], arg[ROWS], e[ROWS], f2[ROWS], finv[ROWS], x[ROWS], fr[ROWS];
            __mmask16 m[ROWS], mnb[ROWS], any = 0;
            for (int u = 0; u < ROWS; u++) {
                const int k = k0 + u, i = i0 + k;
                __mmask16 band;
                geometry<PER, false>(c, t.wrap, xj, yj, zj, X[i], Y[i], Z[i], 0xFFFF, dx[u], dy[u], dz[u], r2[u], band);
                m[u] = tm[CL + k];
                mnb[u] = NB ? tm[2 * CL + k] : 0;
                any |= m[u] | mnb[u];
            }
            if (!any) {  // pass C reads the block's forces
                for (int u = 0; u < ROWS; u++)
                    _mm512_store_ps(tc + (k0 + u) * CL, zero);
                continue;
            }
            for (int u = 0; u < ROWS; u++) {
                arg[u] = _mm512_mul_ps(_mm512_mul_ps(r2[u], iBj), set1(-0.25f * IBF[i0 + k0 + u]));  // -r^2/(4P)
                e[u] = exp_ps(_mm512_max_ps(arg[u], expMin));
            }
            for (int u = 0; u < ROWS; u++) {
                f2[u] = _mm512_fmadd_ps(_mm512_mul_ps(set1(BF[i0 + k0 + u]), Bj), e[u], r2[u]);
                finv[u] = rsqrt_nr(f2[u]);
            }
            for (int u = 0; u < ROWS; u++) {  // x = (dE/df) / f
                const __m512 finv2 = _mm512_mul_ps(finv[u], finv[u]);
                if (SALT) {
                    const __m512 C = _mm512_mul_ps(set1(KQp[i0 + k0 + u]), qj);  // -K q_i q_j
                    const __m512 ek = exp_ps(_mm512_mul_ps(_mm512_mul_ps(f2[u], finv[u]), _mm512_sub_ps(zero, kap)));
                    const __m512 Cg = _mm512_mul_ps(C, _mm512_fnmadd_ps(ek, epsOutInv, epsIn));
                    const __m512 fs = CUT ? _mm512_sub_ps(finv[u], shift) : finv[u];
                    // dE/df = C (kappa ek/epsOut (1/f - shift) - g/f^2)
                    const __m512 dEdf = _mm512_fmsub_ps(_mm512_mul_ps(C, _mm512_mul_ps(kapEps, ek)), fs,
                                                        _mm512_mul_ps(Cg, finv2));
                    x[u] = _mm512_mul_ps(dEdf, finv[u]);
                }
                else
                    x[u] = _mm512_mul_ps(_mm512_mul_ps(set1(KQgp[i0 + k0 + u]), qj), _mm512_mul_ps(finv2, finv[u]));
            }
            for (int u = 0; u < ROWS; u++) {
                const int k = k0 + u;
                // dE/dB_i = (dE/df) B_j e (1 - arg) / (2 f), (dE/df)(df/dr)/r = (dE/df)(1 - e/4) / f
                const __m512 dc = _mm512_maskz_mul_ps(m[u], _mm512_mul_ps(x[u], e[u]), _mm512_fnmadd_ps(arg[u], half, half));
                is.s[0][k] = _mm512_fmadd_ps(dc, Bj, is.s[0][k]);
                accB = _mm512_fmadd_ps(dc, set1(BF[i0 + k]), accB);
                fr[u] = _mm512_maskz_mul_ps(m[u], x[u], _mm512_fnmadd_ps(e[u], quarter, one));
            }
            for (int u = 0; u < ROWS && NB; u++) {  // reaction-field Coulomb + LJ (Reference's formulas); force on i = -dEdR d
                const int i = i0 + k0 + u;
                const __m512 rinv = rsqrt_nr(_mm512_mask_blend_ps(mnb[u], one, r2[u]));
                const __m512 rinv2 = _mm512_mul_ps(rinv, rinv);
                const __m512 sr = _mm512_mul_ps(_mm512_add_ps(set1(HS[i]), hsj), rinv);
                const __m512 sr2 = _mm512_mul_ps(sr, sr), sr6 = _mm512_mul_ps(_mm512_mul_ps(sr2, sr2), sr2);
                const __m512 eps = _mm512_mul_ps(set1(SE[i]), sej);
                const __m512 qq = _mm512_mul_ps(set1(CQ[i]), nqj);
                const __m512 coul = CUT ? _mm512_mul_ps(qq, _mm512_fnmadd_ps(krf2, r2[u], rinv)) : _mm512_mul_ps(qq, rinv);
                const __m512 ljCoul = _mm512_fmadd_ps(_mm512_mul_ps(eps, sr6), _mm512_fmsub_ps(twelve, sr6, six), coul);
                fr[u] = _mm512_mask3_fnmadd_ps(ljCoul, rinv2, fr[u], mnb[u]);  // - dE/dr / r
            }
            for (int u = 0; u < ROWS; u++)
                _mm512_store_ps(tc + (k0 + u) * CL, fr[u]);
        }
        addToDouble(DEDB + j0, accB);
    }
    is.flush();
}

// OBC2 salt-free Pass B: base-2 exp2_ps with precomputed -0.25*log2(e)/B_i (eliminates Cody-Waite & scalar->zmm
// broadcasts), WRAP hoisted per tile, KRF==0 and q_GB==q_NB specialized, shorter live ranges, and certified degree-3
// (1+u)^(-3/2) polynomial on far blocks (maxArg <= -3.00 => u <= 0.015, err64=9.5e-10, err32=3.3e-8) reusing NB's rinv.
template <bool PER, bool CUT, bool NB>
void Avx512GBEngine::pairPassOBC(Part& p, const Tile* t0, const Tile* t1, float* cache, const uint16_t* masks,
                                 const uint8_t* blocks) {
    const PassConsts c = passConsts(st, sp);
    const float* __restrict X = sp.xf.data();
    const float* __restrict Y = sp.yf.data();
    const float* __restrict Z = sp.zf.data();
    const float* __restrict BF = Bf.data();
    const float* __restrict IBF = invBf.data();
    const float* __restrict IBFL2 = invBfM4L2.data();
    const float* __restrict KQgp = KQg.data();
    const float* __restrict Q = st.q.data();
    const float* __restrict CQ = nbCQ.data();
    const float* __restrict NQ = nbQ.data();
    const float* __restrict HS = nbHS.data();
    const float* __restrict SE6 = nbSE6.data();
    double* __restrict DEDB = p.dEdB.data();
    const __m512 one = set1(1.0f), two = set1(2.0f), zero = _mm512_setzero_ps();
    const __m512 quarter = set1(0.25f), half = set1(0.5f), halfLn2 = set1(0.34657359027997265f);
    const __m512 expMin2 = set1(-125.5f);
    const __m512 krf2 = set1((float) (2.0 * st.s.krf));
    double* const iOut[1] = {DEDB};
    RowSums<1> is(iOut);
    auto runLoop = [&](auto krf0Tag, auto sameQTag) {
        constexpr bool KRF0 = decltype(krf0Tag)::value;
        constexpr bool SAMEQ = decltype(sameQTag)::value;
        auto doTile = [&](const Tile& t, ptrdiff_t idx, auto wrapTag) {
            constexpr bool WRAP = decltype(wrapTag)::value;
            is.tile(t.ci);
            const int i0 = t.ci * CL, j0 = t.cj * CL;
            const __m512 xj = _mm512_add_ps(_mm512_load_ps(X + j0), set1(t.sx));
            const __m512 yj = _mm512_add_ps(_mm512_load_ps(Y + j0), set1(t.sy));
            const __m512 zj = _mm512_add_ps(_mm512_load_ps(Z + j0), set1(t.sz));
            const __m512 Bj = _mm512_load_ps(BF + j0), iBj = _mm512_load_ps(IBF + j0), qj = _mm512_load_ps(Q + j0);
            const __m512 nqj = (NB && !SAMEQ) ? _mm512_load_ps(NQ + j0) : qj;
            const __m512 hsj = NB ? _mm512_load_ps(HS + j0) : zero;
            const __m512 sej = NB ? _mm512_load_ps(nbSE.data() + j0) : zero;
            const uint16_t* const tm = masks + idx * 3 * CL;
            float* const tc = cache + idx * CL * CL;
            const uint8_t bmask = blocks[idx];
            __m512 accB = zero;
            for (int k0 = 0; k0 < CL; k0 += ROWS) {
                if (!(bmask >> (k0 / ROWS) & 1))
                    continue;
                uint64_t m64 = 0, nb64 = 0;
                std::memcpy(&m64, tm + CL + k0, 8);
                if constexpr (NB)
                    std::memcpy(&nb64, tm + 2 * CL + k0, 8);
                if ((m64 | nb64) == 0) {
                    for (int u = 0; u < ROWS; u++)
                        _mm512_store_ps(tc + (k0 + u) * CL, zero);
                    continue;
                }
                __m512 r2[ROWS], arg2[ROWS], e[ROWS], rinv[ROWS];
                for (int u = 0; u < ROWS; u++) {
                    const int k = k0 + u, i = i0 + k;
                    __m512 dx, dy, dz;
                    __mmask16 band;
                    geometry<PER, false>(c, WRAP, xj, yj, zj, X[i], Y[i], Z[i], 0xFFFF, dx, dy, dz, r2[u], band);
                    arg2[u] = _mm512_mul_ps(_mm512_mul_ps(r2[u], iBj), set1(IBFL2[i]));
                }
                __m512 maxArg = expMin2;
                if constexpr (NB) {
                    for (int u = 0; u < ROWS; u++) {
                        const int k = k0 + u;
                        const __mmask16 mg = tm[CL + k], mnb = tm[2 * CL + k];
                        rinv[u] = rsqrt_nr(_mm512_mask_blend_ps((__mmask16) (mg | mnb), one, r2[u]));
                        maxArg = _mm512_mask_max_ps(maxArg, mg, maxArg, arg2[u]);
                    }
                }
                for (int u = 0; u < ROWS; u++)
                    e[u] = exp2_ps(_mm512_max_ps(arg2[u], expMin2));
                if constexpr (NB) {
                    if (__builtin_expect(_mm512_cmp_ps_mask(maxArg, set1(-3.00f), _CMP_GT_OQ) == 0, 1)) {
                        const __m512 c3 = set1(-2.115252495e+00f), c2 = set1(1.874326587e+00f), c1 = set1(-1.499997973e+00f);
                        for (int u = 0; u < ROWS; u++) {
                            const int k = k0 + u, i = i0 + k;
                            const __mmask16 mg = tm[CL + k], mnb = tm[2 * CL + k];
                            const __m512 ri = rinv[u], rinv2 = _mm512_mul_ps(ri, ri), rinv3 = _mm512_mul_ps(rinv2, ri);
                            const __m512 ugb = _mm512_mul_ps(_mm512_mul_ps(set1(BF[i]), Bj), _mm512_mul_ps(e[u], rinv2));
                            __m512 poly = _mm512_fmadd_ps(c3, ugb, c2);
                            poly = _mm512_fmadd_ps(poly, ugb, c1);
                            poly = _mm512_fmadd_ps(poly, ugb, one);
                            const __m512 finv3 = _mm512_mul_ps(rinv3, poly);
                            const __m512 x = _mm512_mul_ps(_mm512_mul_ps(set1(KQgp[i]), qj), finv3);
                            const __m512 dc = _mm512_maskz_mul_ps(mg, _mm512_mul_ps(x, e[u]),
                                                                  _mm512_fnmadd_ps(arg2[u], halfLn2, half));
                            is.s[0][k] = _mm512_fmadd_ps(dc, Bj, is.s[0][k]);
                            accB = _mm512_fmadd_ps(dc, set1(BF[i]), accB);
                            __m512 fr = _mm512_maskz_mul_ps(mg, x, _mm512_fnmadd_ps(e[u], quarter, one));
                            const __m512 sig = _mm512_add_ps(set1(HS[i]), hsj);
                            const __m512 sr2 = _mm512_mul_ps(_mm512_mul_ps(sig, sig), rinv2);
                            const __m512 sr6 = _mm512_mul_ps(_mm512_mul_ps(sr2, sr2), sr2);
                            const __m512 eps6 = _mm512_mul_ps(set1(SE6[i]), sej);
                            const __m512 qq = _mm512_mul_ps(set1(CQ[i]), nqj);
                            const __m512 coul = (CUT && !KRF0) ? _mm512_mul_ps(qq, _mm512_fnmadd_ps(krf2, r2[u], ri))
                                                               : _mm512_mul_ps(qq, ri);
                            const __m512 ljCoul = _mm512_fmadd_ps(_mm512_mul_ps(eps6, sr6),
                                                                  _mm512_fmsub_ps(two, sr6, one), coul);
                            fr = _mm512_mask3_fnmadd_ps(ljCoul, rinv2, fr, mnb);
                            _mm512_store_ps(tc + k * CL, fr);
                        }
                        continue;
                    }
                }
                __m512 finv[ROWS];
                for (int u = 0; u < ROWS; u++) {
                    const __m512 f2 = _mm512_fmadd_ps(_mm512_mul_ps(set1(BF[i0 + k0 + u]), Bj), e[u], r2[u]);
                    finv[u] = rsqrt_nr(f2);
                }
                for (int u = 0; u < ROWS; u++) {
                    const int k = k0 + u, i = i0 + k;
                    const __mmask16 mg = tm[CL + k];
                    const __m512 finv2 = _mm512_mul_ps(finv[u], finv[u]);
                    const __m512 x = _mm512_mul_ps(_mm512_mul_ps(set1(KQgp[i]), qj), _mm512_mul_ps(finv2, finv[u]));
                    const __m512 dc = _mm512_maskz_mul_ps(mg, _mm512_mul_ps(x, e[u]),
                                                          _mm512_fnmadd_ps(arg2[u], halfLn2, half));
                    is.s[0][k] = _mm512_fmadd_ps(dc, Bj, is.s[0][k]);
                    accB = _mm512_fmadd_ps(dc, set1(BF[i]), accB);
                    __m512 fr = _mm512_maskz_mul_ps(mg, x, _mm512_fnmadd_ps(e[u], quarter, one));
                    if constexpr (NB) {
                        const __mmask16 mnb = tm[2 * CL + k];
                        const __m512 ri = rinv[u], rinv2 = _mm512_mul_ps(ri, ri);
                        const __m512 sig = _mm512_add_ps(set1(HS[i]), hsj);
                        const __m512 sr2 = _mm512_mul_ps(_mm512_mul_ps(sig, sig), rinv2);
                        const __m512 sr6 = _mm512_mul_ps(_mm512_mul_ps(sr2, sr2), sr2);
                        const __m512 eps6 = _mm512_mul_ps(set1(SE6[i]), sej);
                        const __m512 qq = _mm512_mul_ps(set1(CQ[i]), nqj);
                        const __m512 coul = (CUT && !KRF0) ? _mm512_mul_ps(qq, _mm512_fnmadd_ps(krf2, r2[u], ri))
                                                           : _mm512_mul_ps(qq, ri);
                        const __m512 ljCoul = _mm512_fmadd_ps(_mm512_mul_ps(eps6, sr6),
                                                              _mm512_fmsub_ps(two, sr6, one), coul);
                        fr = _mm512_mask3_fnmadd_ps(ljCoul, rinv2, fr, mnb);
                    }
                    _mm512_store_ps(tc + k * CL, fr);
                }
            }
            addToDouble(DEDB + j0, accB);
        };
        for (const Tile* tp = t0; tp != t1; tp++) {
            const ptrdiff_t idx = tp - t0;
            if (PER && tp->wrap)
                doTile(*tp, idx, std::true_type());
            else
                doTile(*tp, idx, std::false_type());
        }
    };
    if (NB && krfZero && sameQ)
        runLoop(std::true_type(), std::true_type());
    else
        runLoop(std::false_type(), std::false_type());
    is.flush();
}

#define INSTANTIATE(PER, CUT) \
    template void Avx512GBEngine::pairPass<PER, CUT, false, false>(Part&, const Tile*, const Tile*, float*, const uint16_t*, const uint8_t*); \
    template void Avx512GBEngine::pairPass<PER, CUT, false, true>(Part&, const Tile*, const Tile*, float*, const uint16_t*, const uint8_t*); \
    template void Avx512GBEngine::pairPass<PER, CUT, true, false>(Part&, const Tile*, const Tile*, float*, const uint16_t*, const uint8_t*); \
    template void Avx512GBEngine::pairPass<PER, CUT, true, true>(Part&, const Tile*, const Tile*, float*, const uint16_t*, const uint8_t*); \
    template void Avx512GBEngine::pairPassOBC<PER, CUT, false>(Part&, const Tile*, const Tile*, float*, const uint16_t*, const uint8_t*); \
    template void Avx512GBEngine::pairPassOBC<PER, CUT, true>(Part&, const Tile*, const Tile*, float*, const uint16_t*, const uint8_t*);
FASTGB_GEOMETRIES(INSTANTIATE)
