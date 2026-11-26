// Passes A (values) and C (derivatives -> forces) over the Born integrals, and exactBatch() for the excluded and
// close pairs in double (see Avx512Engine.h).
#include "Avx512Engine.h"
#include "Avx512Math.h"
#include <algorithm>
#include <type_traits>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

static_assert(sizeof(OpenMM::Vec3) == 3 * sizeof(double), "Vec3 layout");

namespace {

FASTGB_COLD __mmask16 fixNeck(const FastStatic& st, const FastStep& sp, __mmask16 m, __mmask16 band, int i, int cj) {
    for (unsigned b = band; b; b &= b - 1) {
        const int l = __builtin_ctz(b), j = cj * CL + l;
        if (sp.exact.neckOn(i, j, st.s.offsetRadius[i], st.s.offsetRadius[j], st.s.offset, st.s.neckCut))
            m |= (__mmask16) (1u << l);
        else
            m &= (__mmask16) ~(1u << l);
    }
    return m;
}

FASTGB_COLD void gatherNeck(const FastStatic& st, int i, int j0, __m512i rj, __mmask16 mn, __m512& m0a, __m512& d0a,
                            __m512& m0b, __m512& d0b) {
    const __m512i ia = _mm512_add_epi32(_mm512_set1_epi32(st.ri[i]), _mm512_load_si512(&st.riStride[j0]));
    const __m512i ib = _mm512_add_epi32(rj, _mm512_set1_epi32(st.riStride[i]));
    m0a = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mn, ia, st.m0.data(), 4);
    d0a = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mn, ia, st.d0.data(), 4);
    m0b = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mn, ib, st.m0.data(), 4);
    d0b = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mn, ib, st.d0.data(), 4);
}

// acc[c][a] += slot terms O[c] of the blocks from blk on whose pairs are done (Part::exSlot): each atom's terms in
// pair order, as a scatter adds them. Returns the next block.
template <int C>
size_t addSlots(const Part& p, double* const* acc, size_t blk, int done) {
    for (; blk < p.exReady.size() && p.exReady[blk] <= done; blk++) {
        const int a0 = p.exA0 + 8 * (int) blk;
        __m512d v[C];
        for (int c = 0; c < C; c++)
            v[c] = _mm512_load_pd(acc[c] + a0);
        for (int k = p.exRow[blk]; k < p.exRow[blk + 1]; k++) {
            const __m256i slot = _mm256_load_si256((const __m256i*) &p.exSlot[8 * k]);
            for (int c = 0; c < C; c++)
                v[c] = _mm512_add_pd(v[c], _mm512_i32gather_pd(slot, p.exO[c].data(), 8));
        }
        for (int c = 0; c < C; c++)
            _mm512_store_pd(acc[c] + a0, v[c]);
    }
    return blk;
}

} // namespace

// Pass A keeps each row's final pair mask (0 in skipped row blocks) and 1/r (in its blocks with pairs) in
// masks[3 CL tile + row] and cache[CL * CL * tile]; passes B (1/r) and C take them from there instead of recomputing
// them. It also decides pass B's pairs, in every row: masks[3 CL tile + CL + row] the GB pairs (excluded ones too) and
// masks[3 CL tile + 2 CL + row] the NonbondedForce pairs (r^2 <= rc^2, not excluded).
// blocks[tile] bit 4 + b: row block b has pairs or lanes in the cutoff band (before the close pairs leave for
// exactBatch); bit b: the same, or the tile has excluded pairs (masked out here, not in pass B). Passes B, C and energy
// skip the blocks without bit b: none of their pairs is there (pass C adds pass B's forces of the block too).
template <bool PER, bool CUT, bool NECK, bool DERIV, bool USE_RCP>
__attribute__((noinline)) void Avx512GBEngine::bornPassImpl(Part& p, const Tile* t0, const Tile* t1, uint16_t* rows,
                                                            float* cache, uint16_t* masks, uint8_t* blocks) {
    static_assert(CL / ROWS == 4, "blocks[] holds 4 row blocks per pass");
    const PassConsts c = passConsts(st, sp);
    const float* __restrict X = sp.xf.data();
    const float* __restrict Y = sp.yf.data();
    const float* __restrict Z = sp.zf.data();
    const float* __restrict SR = st.sr.data();
    const float* __restrict S2 = sr2.data();
    const float* __restrict S3 = sr3.data();
    const float* __restrict OR = st.orr.data();
    const float* __restrict AS = st.absSr.data();
    const float* __restrict RAD = st.rad.data();
    const int32_t* __restrict RI = st.ri.data();
    const float* __restrict RM0 = rowM0.data();
    const float* __restrict RD0 = rowD0.data();
    const float* __restrict CM0 = colM0.data();
    const float* __restrict CD0 = colD0.data();
    const float* __restrict DEDI = dEdIf.data();
    double* __restrict Iacc = p.I.data();
    double* __restrict FX = p.fx.data();
    double* __restrict FY = p.fy.data();
    double* __restrict FZ = p.fz.data();
    const uint16_t* valid = st.valid.data();
    double* const iOut[3] = {DERIV ? FX : Iacc, FY, FZ};
    RowSums<DERIV ? 3 : 1> is(iOut);
    uint64_t vec = 0, slowCount = 0, neckCount = 0;
    // Tile classes: 0 near (series validity checks, slow path, neck), 1 neck only, 2 deg-8,
    // 3 deg-4 (NECK) or deg-3 (OBC, u <= 0.04), 4 deg-2 (OBC, u <= 0.0095).
    // PLAIN: off-diagonal, every atom valid, no exclusions, no minimum image (most tiles): constant row masks.
    const bool profFlag = prof;
    const bool exclLoopFlag = exclLoop;
    const bool useGatherFlag = useGather;
    auto tileLoop = [this, &c, X, Y, Z, SR, S2, S3, OR, AS, RAD, RI, RM0, RD0, CM0, CD0, DEDI, Iacc, FX, FY, FZ,
                     valid, t0, cache, masks, blocks, profFlag, exclLoopFlag, useGatherFlag,
                     &p, &is, &vec, &slowCount, &neckCount](
                        const Tile& t, const uint16_t* excl, auto clsTag, auto plainTag, auto innerTag) {
        constexpr int CLS = decltype(clsTag)::value;
        constexpr bool PLAIN = decltype(plainTag)::value;
        constexpr bool INNER = decltype(innerTag)::value;
        const __m512 umax = set1(SERIES_UMAX), one = set1(1.0f), zero = _mm512_setzero_ps();
        const __m512 neckCut = set1(st.neckCut), ns = set1(st.neckScale), nband = set1(1e-5f);
        const __m512i laneIdx = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const int i0 = t.ci * CL, j0 = t.cj * CL;
        const bool self = t.ci == t.cj, neckTile = CLS <= 1;
        const __m512 xj = _mm512_add_ps(_mm512_load_ps(X + j0), set1(t.sx));
        const __m512 yj = _mm512_add_ps(_mm512_load_ps(Y + j0), set1(t.sy));
        const __m512 zj = _mm512_add_ps(_mm512_load_ps(Z + j0), set1(t.sz));
        const __m512 sj = NECK ? _mm512_load_ps(SR + j0) : zero;
        const __m512 oj = (CLS == 0 && !DERIV) ? _mm512_load_ps(OR + j0) : zero;
        const __m512 aj = (CLS == 0 && !DERIV) ? _mm512_load_ps(AS + j0) : zero;
        const __m512 s2j = !NECK ? _mm512_load_ps(S2 + j0) : zero;
        const __m512 s3j = !NECK ? _mm512_load_ps(S3 + j0) : zero;
        auto slowLanes = [&](__mmask16 mm, __m512 r, __m512 u1, __m512 u2, int i) {
            __mmask16 ok = _mm512_mask_cmp_ps_mask(mm, r, _mm512_add_ps(set1(OR[i]), aj), _CMP_GE_OQ);
            ok = _mm512_mask_cmp_ps_mask(ok, u1, umax, _CMP_LE_OQ);
            ok = _mm512_mask_cmp_ps_mask(ok, r, _mm512_add_ps(oj, set1(AS[i])), _CMP_GE_OQ);
            ok = _mm512_mask_cmp_ps_mask(ok, u2, umax, _CMP_LE_OQ);
            return (__mmask16) (mm & ~ok);
        };
        const __m512 radj = NECK ? _mm512_load_ps(RAD + j0) : zero;
        const __m512i rj = NECK ? _mm512_load_si512(RI + j0) : _mm512_setzero_si512();
        const __m512 gj = DERIV ? _mm512_load_ps(DEDI + j0) : zero;
        const __mmask16 vj = valid[t.cj], vi = valid[t.ci];
        __m512 accJ = zero, accX = zero, accY = zero, accZ = zero;
        const float* const fc = cache + (&t - t0) * CL * CL;  // pass B's radial force factors
        uint16_t* const tm = masks + (&t - t0) * 3 * CL;  // rows: pass A/C mask, pass B GB mask, pass B NB mask
        const unsigned bits = DERIV ? blocks[&t - t0] : 0;
        unsigned live = 0, ex = 0;  // pass A: blocks with pairs or band lanes / with excluded pairs
        for (int k0 = 0; k0 < CL; k0 += ROWS) {  // each block below runs over all ROWS rows (see ROWS)
            if (DERIV && !(bits >> (k0 / ROWS) & 1))  // pass B's blocks: C also adds B's forces
                continue;
            if constexpr (!NECK) {
                auto evalP = [](__m512 u) {
                    if constexpr (CLS == 4) return poly2(SERIES2_P, u);
                    else if constexpr (CLS == 3) return poly3(SERIES3_P, u);
                    else return poly8(SERIES_P, u);
                };
                auto evalQ = [](__m512 u) {
                    if constexpr (CLS == 4) return poly2(SERIES2_Q, u);
                    else if constexpr (CLS == 3) return poly3(SERIES3_Q, u);
                    else return poly8(SERIES_Q, u);
                };
                if constexpr (!DERIV) {  // OBC Pass A: fused accumulation; INNER skips cutoff/band/any/blend
                    __m512 r2[ROWS], rinv2[ROWS];
                    __mmask16 m[ROWS], slow[ROWS], any = 0;
                    if constexpr (INNER) {
                        const uint64_t all1 = ~0ULL;
                        std::memcpy(tm + CL + k0, &all1, 8);
                        std::memcpy(tm + 2 * CL + k0, &all1, 8);
                        for (int u = 0; u < ROWS; u++) {
                            const int i = i0 + k0 + u;
                            __m512 dx, dy, dz;
                            __mmask16 band;
                            geometry<PER, false>(c, false, xj, yj, zj, X[i], Y[i], Z[i], 0xFFFF, dx, dy, dz, r2[u], band);
                            m[u] = 0xFFFF;
                        }
                        if (__builtin_expect(profFlag, 0))
                            vec += ROWS;
                    }
                    else {
                        for (int u = 0; u < ROWS; u++) {
                            const int k = k0 + u, i = i0 + k;
                            const __mmask16 m0 = PLAIN ? 0xFFFF : (vi >> k & 1) ? (self ? (__mmask16) (vj & (0xFFFFu << (k + 1))) : vj) : 0;
                            const __mmask16 xk = !PLAIN && excl ? excl[k] : 0;
                            const __mmask16 xa = exclLoopFlag ? xk : 0;
                            ex |= (xa != 0) << (k0 / ROWS);
                            __m512 dx, dy, dz;
                            __mmask16 band;
                            __mmask16 mg = geometry<PER, CUT>(c, !PLAIN && t.wrap, xj, yj, zj, X[i], Y[i], Z[i], m0, dx, dy, dz, r2[u], band);
                            __mmask16 mnb = mg;
                            if (CUT && band)
                                fixCutoff2(st, sp, mg, mnb, band, i, t.cj);
                            tm[CL + k] = mg;
                            tm[2 * CL + k] = mnb & ~xk;
                            m[u] = mg & ~xa;
                            band &= ~xa;
                            if (__builtin_expect(profFlag, 0))
                                vec += m[u] != 0;
                            any |= (__mmask16) (m[u] | band);
                        }
                        live |= (any != 0) << (k0 / ROWS);
                        if (!any) {
                            for (int u = 0; u < ROWS; u++)
                                tm[k0 + u] = 0;
                            continue;
                        }
                    }
                    for (int u = 0; u < ROWS; u++) {
                        const __m512 r2s = INNER ? r2[u] : _mm512_mask_blend_ps(m[u], one, r2[u]);
                        if constexpr (!USE_RCP || CLS == 0) {
                            const __m512 rinv = rsqrt_nr(r2s);
                            rinv2[u] = _mm512_mul_ps(rinv, rinv);
                            if constexpr (CLS == 0) {
                                const int i = i0 + k0 + u;
                                const __m512 rv = _mm512_mul_ps(r2[u], rinv);
                                slow[u] = slowLanes(m[u], rv, _mm512_mul_ps(s2j, rinv2[u]), _mm512_mul_ps(set1(S2[i]), rinv2[u]), i);
                            }
                        }
                        else
                            rinv2[u] = rcp_nr(r2s);
                    }
                    if constexpr (CLS == 0) {
                        for (int u = 0; u < ROWS; u++) {
                            if (!slow[u])
                                continue;
                            slowCount++;
                            if (p.qn + CL > (int) p.qJ.size()) {
                                p.qJ.resize(2 * p.qJ.size() + 4 * CL);
                                p.qI.resize(p.qJ.size());
                            }
                            _mm512_mask_compressstoreu_epi32(p.qJ.data() + p.qn, slow[u], _mm512_add_epi32(_mm512_set1_epi32(j0), laneIdx));
                            _mm512_storeu_si512(p.qI.data() + p.qn, _mm512_set1_epi32(i0 + k0 + u));
                            p.qn += __builtin_popcount(slow[u]);
                            m[u] &= (__mmask16) ~slow[u];
                        }
                    }
                    if constexpr (INNER && CLS != 0) {
                        const uint64_t all1 = ~0ULL;
                        std::memcpy(tm + k0, &all1, 8);
                    }
                    for (int u = 0; u < ROWS; u++) {
                        const int k = k0 + u, i = i0 + k;
                        if constexpr (!(INNER && CLS != 0))
                            tm[k] = m[u];
                        const __m512 rinv4 = _mm512_mul_ps(rinv2[u], rinv2[u]);
                        const __m512 u1 = _mm512_mul_ps(s2j, rinv2[u]);
                        const __m512 u2 = _mm512_mul_ps(set1(S2[i]), rinv2[u]);
                        const __m512 v0 = _mm512_mul_ps(s3j, rinv4);
                        const __m512 v1 = _mm512_mul_ps(set1(S3[i]), rinv4);
                        if constexpr (INNER && CLS != 0) {
                            is.s[0][k] = _mm512_fmadd_ps(v0, evalP(u1), is.s[0][k]);
                            accJ = _mm512_fmadd_ps(v1, evalP(u2), accJ);
                        }
                        else {
                            is.s[0][k] = _mm512_mask3_fmadd_ps(v0, evalP(u1), is.s[0][k], m[u]);
                            accJ = _mm512_mask3_fmadd_ps(v1, evalP(u2), accJ, m[u]);
                        }
                    }
                }
                else {  // OBC Pass C: no cutoff checks, fused accumulation eliminates v0/v1/p0 arrays
                    __m512 dx[ROWS], dy[ROWS], dz[ROWS], r2[ROWS], rinv2[ROWS];
                    __mmask16 m[ROWS];
                    for (int u = 0; u < ROWS; u++) {
                        const int k = k0 + u, i = i0 + k;
                        __mmask16 band;
                        geometry<PER, false>(c, !PLAIN && t.wrap, xj, yj, zj, X[i], Y[i], Z[i], 0xFFFF, dx[u], dy[u], dz[u], r2[u], band);
                        m[u] = tm[k];
                    }
                    for (int u = 0; u < ROWS; u++) {
                        const __m512 r2s = _mm512_mask_blend_ps(m[u], one, r2[u]);
                        if constexpr (!USE_RCP) {
                            const __m512 rinv = rsqrt_nr(r2s);
                            rinv2[u] = _mm512_mul_ps(rinv, rinv);
                        }
                        else
                            rinv2[u] = rcp_nr(r2s);
                    }
                    for (int u = 0; u < ROWS; u++) {
                        const int k = k0 + u, i = i0 + k;
                        const __m512 rinv4 = _mm512_mul_ps(rinv2[u], rinv2[u]);
                        const __m512 rinv6 = _mm512_mul_ps(rinv4, rinv2[u]);
                        const __m512 u1 = _mm512_mul_ps(s2j, rinv2[u]);
                        const __m512 u2 = _mm512_mul_ps(set1(S2[i]), rinv2[u]);
                        const __m512 v0 = _mm512_mul_ps(s3j, evalQ(u1));
                        const __m512 v1 = _mm512_mul_ps(_mm512_mul_ps(gj, set1(S3[i])), evalQ(u2));
                        const __m512 fs = _mm512_maskz_mul_ps(m[u], _mm512_fmadd_ps(set1(DEDI[i]), v0, v1), rinv6);
                        const __m512 fr = _mm512_sub_ps(_mm512_load_ps(fc + k * CL), fs);
                        is.s[0][k] = _mm512_fmadd_ps(fr, dx[u], is.s[0][k]);
                        is.s[1][k] = _mm512_fmadd_ps(fr, dy[u], is.s[1][k]);
                        is.s[2][k] = _mm512_fmadd_ps(fr, dz[u], is.s[2][k]);
                        accX = _mm512_fnmadd_ps(fr, dx[u], accX);
                        accY = _mm512_fnmadd_ps(fr, dy[u], accY);
                        accZ = _mm512_fnmadd_ps(fr, dz[u], accZ);
                    }
                }
                continue;
            }
            // GBneck2 family (NECK == true): kept bitwise identical to baseline
            __m512 dx[ROWS], dy[ROWS], dz[ROWS], r2[ROWS], rinv[ROWS], r[ROWS], v0[ROWS], v1[ROWS];
            __mmask16 m[ROWS], slow[ROWS], any = 0;
            for (int u = 0; u < ROWS; u++) {
                const int k = k0 + u, i = i0 + k;
                const __mmask16 m0 = PLAIN ? 0xFFFF : (vi >> k & 1) ? (self ? (__mmask16) (vj & (0xFFFFu << (k + 1))) : vj) : 0;
                const __mmask16 xk = !PLAIN && excl ? excl[k] : 0;  // NonbondedForce exclusions
                const __mmask16 xa = exclLoop ? xk : 0;               // and left out of the Born sums (exactBatch)
                ex |= (xa != 0) << k0 / ROWS;
                __mmask16 band;
                __mmask16 mg = geometry<PER, CUT>(c, !PLAIN && t.wrap, xj, yj, zj, X[i], Y[i], Z[i], DERIV ? m0 & ~xa : m0, dx[u],
                                                  dy[u], dz[u], r2[u], band);
                if (DERIV)
                    m[u] = tm[k];
                else {  // pass A decides pass B's pairs too: GB (excluded pairs included) and NonbondedForce
                    __mmask16 mnb = mg;  // r < rc (r <= rc for OBC) and r^2 <= rc^2 differ only in the band
                    if (CUT && band)
                        fixCutoff2(st, sp, mg, mnb, band, i, t.cj);
                    tm[CL + k] = mg;
                    tm[2 * CL + k] = mnb & ~xk;
                    m[u] = mg & ~xa;
                    band &= ~xa;
                }
                vec += m[u] != 0;
                any |= DERIV ? m[u] : (__mmask16) (m[u] | band);  // pass B's NonbondedForce pairs: r^2 <= rc^2
            }
            live |= (any != 0) << k0 / ROWS;
            if (!any && !DERIV) {
                for (int u = 0; u < ROWS; u++)
                    tm[k0 + u] = 0;
                continue;
            }
            for (int u = 0; u < ROWS; u++) {
                const int i = i0 + k0 + u;
                rinv[u] = rsqrt_nr(_mm512_mask_blend_ps(m[u], one, r2[u]));
                r[u] = _mm512_mul_ps(r2[u], rinv[u]);
                const __m512 t1 = _mm512_mul_ps(sj, rinv[u]), u1 = _mm512_mul_ps(t1, t1);
                const __m512 t2 = _mm512_mul_ps(set1(SR[i]), rinv[u]), u2 = _mm512_mul_ps(t2, t2);
                if (CLS == 0 && !DERIV)
                    slow[u] = slowLanes(m[u], r[u], u1, u2, i);
                if (!DERIV) {
                    const __m512 c1 = _mm512_mul_ps(_mm512_mul_ps(t1, u1), rinv[u]), c2 = _mm512_mul_ps(_mm512_mul_ps(t2, u2), rinv[u]);
                    v0[u] = _mm512_mul_ps(c1, CLS == 3 ? poly4(SERIES4_P, u1) : poly8(SERIES_P, u1));
                    v1[u] = _mm512_mul_ps(c2, CLS == 3 ? poly4(SERIES4_P, u2) : poly8(SERIES_P, u2));
                }
                else {  // dT/dr = -s^3/r^5 Q(u)
                    const __m512 rinv2 = _mm512_mul_ps(rinv[u], rinv[u]);
                    const __m512 c1 = _mm512_mul_ps(_mm512_mul_ps(t1, u1), rinv2), c2 = _mm512_mul_ps(_mm512_mul_ps(t2, u2), rinv2);
                    v0[u] = _mm512_sub_ps(zero, _mm512_mul_ps(c1, CLS == 3 ? poly4(SERIES4_Q, u1) : poly8(SERIES_Q, u1)));
                    v1[u] = _mm512_sub_ps(zero, _mm512_mul_ps(c2, CLS == 3 ? poly4(SERIES4_Q, u2) : poly8(SERIES_Q, u2)));
                }
            }
            for (int u = 0; u < ROWS && CLS == 0 && !DERIV; u++) {  // close pairs leave the vector path; exactBatch() does them in double
                if (!slow[u])
                    continue;
                slowCount++;
                if (p.qn + CL > (int) p.qJ.size()) {
                    p.qJ.resize(2 * p.qJ.size() + 4 * CL);
                    p.qI.resize(p.qJ.size());
                }
                _mm512_mask_compressstoreu_epi32(p.qJ.data() + p.qn, slow[u], _mm512_add_epi32(_mm512_set1_epi32(j0), laneIdx));
                _mm512_storeu_si512(p.qI.data() + p.qn, _mm512_set1_epi32(i0 + k0 + u));
                p.qn += __builtin_popcount(slow[u]);
                m[u] &= (__mmask16) ~slow[u];
            }
            for (int u = 0; u < ROWS && neckTile && t.neck; u++) {
                const int i = i0 + k0 + u;
                const __m512 thr = _mm512_add_ps(_mm512_add_ps(set1(RAD[i]), radj), neckCut);
                __mmask16 mn = _mm512_mask_cmp_ps_mask(m[u], r[u], thr, _CMP_LE_OQ);
                const __mmask16 nb = _mm512_mask_cmp_ps_mask(m[u], _mm512_abs_ps(_mm512_sub_ps(r[u], thr)),
                                                             _mm512_mul_ps(thr, nband), _CMP_LE_OQ);
                if (nb)
                    mn = fixNeck(st, sp, mn, nb, i, t.cj);
                if (mn) {
                    neckCount++;
                    __m512 m0a, d0a, m0b, d0b;
                    if (!useGather) {
                        const int a = RI[i] * CL;
                        m0a = _mm512_permutexvar_ps(rj, _mm512_load_ps(RM0 + a));
                        d0a = _mm512_permutexvar_ps(rj, _mm512_load_ps(RD0 + a));
                        m0b = _mm512_permutexvar_ps(rj, _mm512_load_ps(CM0 + a));
                        d0b = _mm512_permutexvar_ps(rj, _mm512_load_ps(CD0 + a));
                    }
                    else
                        gatherNeck(st, i, j0, rj, mn, m0a, d0a, m0b, d0b);
                    const __m512 xa = _mm512_sub_ps(r[u], d0a), xb = _mm512_sub_ps(r[u], d0b);
                    const __m512 xa2 = _mm512_mul_ps(xa, xa), xb2 = _mm512_mul_ps(xb, xb);
                    const __m512 xa4 = _mm512_mul_ps(xa2, xa2), xb4 = _mm512_mul_ps(xb2, xb2);
                    const __m512 dena = _mm512_fmadd_ps(_mm512_mul_ps(xa4, xa2), set1(300000.0f), _mm512_fmadd_ps(xa2, set1(100.0f), one));
                    const __m512 denb = _mm512_fmadd_ps(_mm512_mul_ps(xb4, xb2), set1(300000.0f), _mm512_fmadd_ps(xb2, set1(100.0f), one));
                    const __m512 inva = rcp_nr(dena), invb = rcp_nr(denb);
                    const __m512 na = _mm512_mul_ps(_mm512_mul_ps(ns, m0a), inva), nbv = _mm512_mul_ps(_mm512_mul_ps(ns, m0b), invb);
                    if (!DERIV) {
                        v0[u] = _mm512_mask_add_ps(v0[u], mn, v0[u], na);
                        v1[u] = _mm512_mask_add_ps(v1[u], mn, v1[u], nbv);
                    }
                    else {
                        const __m512 numa = _mm512_fmadd_ps(_mm512_mul_ps(xa4, xa), set1(1800000.0f), _mm512_mul_ps(xa, set1(200.0f)));
                        const __m512 numb = _mm512_fmadd_ps(_mm512_mul_ps(xb4, xb), set1(1800000.0f), _mm512_mul_ps(xb, set1(200.0f)));
                        v0[u] = _mm512_mask_sub_ps(v0[u], mn, v0[u], _mm512_mul_ps(_mm512_mul_ps(na, inva), numa));
                        v1[u] = _mm512_mask_sub_ps(v1[u], mn, v1[u], _mm512_mul_ps(_mm512_mul_ps(nbv, invb), numb));
                    }
                }
            }
            for (int u = 0; u < ROWS && !DERIV; u++)
                tm[k0 + u] = m[u];
            for (int u = 0; u < ROWS; u++) {
                const int k = k0 + u;
                if constexpr (!DERIV) {  // pass A has one i-side sum
                    is.s[0][k] = _mm512_mask_add_ps(is.s[0][k], m[u], is.s[0][k], v0[u]);
                    accJ = _mm512_mask_add_ps(accJ, m[u], accJ, v1[u]);
                }
                else {
                    const __m512 g = _mm512_fmadd_ps(set1(DEDI[i0 + k]), v0[u], _mm512_mul_ps(gj, v1[u]));
                    const __m512 fr = _mm512_add_ps(_mm512_maskz_mul_ps(m[u], g, rinv[u]), _mm512_load_ps(fc + k * CL));
                    const __m512 fxv = _mm512_mul_ps(fr, dx[u]), fyv = _mm512_mul_ps(fr, dy[u]), fzv = _mm512_mul_ps(fr, dz[u]);
                    is.s[0][k] = _mm512_add_ps(is.s[0][k], fxv);
                    is.s[1][k] = _mm512_add_ps(is.s[1][k], fyv);
                    is.s[2][k] = _mm512_add_ps(is.s[2][k], fzv);
                    accX = _mm512_sub_ps(accX, fxv);
                    accY = _mm512_sub_ps(accY, fyv);
                    accZ = _mm512_sub_ps(accZ, fzv);
                }
            }
        }
        if (!DERIV) {
            blocks[&t - t0] = INNER ? (uint8_t) 0xFF : (uint8_t) (ex | live | live << 4);  // pass B: excluded pairs too
            addToDouble(Iacc + j0, accJ);
        }
        else {
            addToDouble(FX + j0, accX);
            addToDouble(FY + j0, accY);
            addToDouble(FZ + j0, accZ);
        }
    };
    for (const Tile* tp = t0; tp != t1; tp++) {
        const Tile& t = *tp;
        is.tile(t.ci);
        if constexpr (!NECK && DERIV) {
            auto runC = [&](auto cls) {
                if (!(PER && t.wrap))
                    tileLoop(t, nullptr, cls, std::true_type(), std::false_type());
                else
                    tileLoop(t, nullptr, cls, std::false_type(), std::false_type());
            };
            if (!t.close && t.obcSeries == 2)
                runC(std::integral_constant<int, 4>());
            else if (!t.close && t.obcSeries == 1)
                runC(std::integral_constant<int, 3>());
            else
                runC(std::integral_constant<int, 2>());
            continue;
        }
        const uint16_t* excl = hasNB ? exclRows(t.ci, t.cj) : nullptr;
        const bool plain = plainTile(t, excl);
        auto run = [&](auto cls) {
            constexpr int CLS = decltype(cls)::value;
            if constexpr (!NECK && CUT && (CLS == 0 || CLS == 2)) {
                if (plain) {
                    if (t.inner)
                        tileLoop(t, excl, cls, std::true_type(), std::true_type());
                    else
                        tileLoop(t, excl, cls, std::true_type(), std::false_type());
                }
                else
                    tileLoop(t, excl, cls, std::false_type(), std::false_type());
            }
            else {
                if (plain)
                    tileLoop(t, excl, cls, std::true_type(), std::false_type());
                else
                    tileLoop(t, excl, cls, std::false_type(), std::false_type());
            }
        };
        if (t.close)
            run(std::integral_constant<int, 0>());
        else if constexpr (NECK) {
            if (t.neck)
                run(std::integral_constant<int, 1>());
            else if (t.far4)
                run(std::integral_constant<int, 3>());
            else
                run(std::integral_constant<int, 2>());
        }
        else {
            if (t.obcSeries == 2)
                run(std::integral_constant<int, 4>());
            else if (t.obcSeries == 1)
                run(std::integral_constant<int, 3>());
            else
                run(std::integral_constant<int, 2>());
        }
        if (!DERIV && nt > 1)
            rows[tp - t0] = NECK ? costBC(t, plain, blocks[tp - t0]) : costBCOBC(t, plain, blocks[tp - t0]);
    }
    is.flush();
    if (prof) {
        p.nVec[DERIV] += vec;
        p.nSlow[DERIV] += slowCount;
        p.nNeck[DERIV] += neckCount;
    }
}

template <bool PER, bool CUT, bool NECK, bool DERIV>
void Avx512GBEngine::bornPass(Part& p, const Tile* t0, const Tile* t1, uint16_t* rows, float* cache, uint16_t* masks,
                              uint8_t* blocks) {
    if constexpr (!NECK) {
        if (isIcx)
            bornPassImpl<PER, CUT, NECK, DERIV, true>(p, t0, t1, rows, cache, masks, blocks);
        else
            bornPassImpl<PER, CUT, NECK, DERIV, false>(p, t0, t1, rows, cache, masks, blocks);
    }
    else
        bornPassImpl<PER, CUT, NECK, DERIV, false>(p, t0, t1, rows, cache, masks, blocks);
}

// Born-integral terms of a list of pairs (the excluded/bonded pairs, and the close pairs queued by bornPass), exactly
// in double from the double positions with the Reference platform's distance arithmetic and Lepton's branch
// conventions: values and dT/dr (pass A: values into I, and if forces dx, dy, dz, r and dT/dr kept per pair) or
// chain-rule forces (pass C, from the kept terms and dE/dI in double, over the same pair list). Batches of 8; pass A
// runs EXACT_STEP / 8 of them per step with their statement blocks interleaved, so that their long dependency chains
// overlap. The excluded pairs' terms go to their slots (Part::exSlot) instead of a scatter.
template <bool PER, bool CUT, bool NECK, bool OBC, bool DERIV, bool STATIC>
void Avx512GBEngine::exactBatch(Part& p, const int* PI, const int* PJ, int np, bool forces) {
    if (np <= 0)
        return;
    const GBSetup& s = st.s;
    const double* P = reinterpret_cast<const double*>(sp.exact.pos->data());  // Vec3 = 3 contiguous doubles
    const double* ORD = s.offsetRadius.data();
    const double* SRD = s.scaledRadius.data();
    const int* RID = s.radiusIndex.data();
    const double* M0 = s.m0.data();
    const double* D0 = s.d0.data();
    const double* G = dEdId.data();
    const bool useGath = !isIcx;
    const __m512d L[3] = {_mm512_set1_pd(sp.L[0]), _mm512_set1_pd(sp.L[1]), _mm512_set1_pd(sp.L[2])};
    const __m512d iL[3] = {_mm512_set1_pd(1.0 / sp.L[0]), _mm512_set1_pd(1.0 / sp.L[1]), _mm512_set1_pd(1.0 / sp.L[2])};
    const __m512d one = _mm512_set1_pd(1.0), rc = _mm512_set1_pd(st.gbRc);
    const __m512d offset = _mm512_set1_pd(s.offset), neckCut = _mm512_set1_pd(s.neckCut), ns = _mm512_set1_pd(s.neckScale);
    const __m512d nz = _mm512_set1_pd(-0.0);  // the slot term of a lane out of range: adds nothing
    const __m256i nr = _mm256_set1_epi32(s.numRadii);
    double* const acc[3] = {DERIV ? p.fx.data() : p.I.data(), p.fy.data(), p.fz.data()};
    size_t blk = 0;  // the next block of slots to add
    AVec<double>* geom = p.geo[STATIC];
    if (DERIV) {
        for (int p0 = 0; p0 < np; p0 += 8) {
            const __mmask8 valid = (__mmask8) ((1u << min(8, np - p0)) - 1);
            const __m256i vi = _mm256_maskz_loadu_epi32(valid, PI + p0), vj = _mm256_maskz_loadu_epi32(valid, PJ + p0);
            __m512d d[6];  // dx, dy, dz, r, dT(i <- j)/dr, dT(j <- i)/dr
            for (int c = 0; c < 6; c++)
                d[c] = _mm512_load_pd(geom[c].data() + p0);
            const __mmask8 in = CUT ? _mm512_mask_cmp_pd_mask(valid, d[3], rc, _CMP_LT_OQ) : valid;
            __m512d gi, gj;
            if (useGath) {
                gi = _mm512_i32gather_pd(vi, G, 8);
                gj = _mm512_i32gather_pd(vj, G, 8);
            }
            else {
                alignas(32) int32_t ia[8], ja[8];
                _mm256_store_si256((__m256i*) ia, vi);
                _mm256_store_si256((__m256i*) ja, vj);
                gi = gather8(G, ia);
                gj = gather8(G, ja);
            }
            const __m512d fr = _mm512_mul_pd(_mm512_fmadd_pd(gi, d[4], _mm512_mul_pd(gj, d[5])), rcp_pd(d[3]));
            const __m512d f[3] = {_mm512_mul_pd(fr, d[0]), _mm512_mul_pd(fr, d[1]), _mm512_mul_pd(fr, d[2])};
            if (STATIC) {  // atom i: f, atom j: -f
                for (int c = 0; c < 3; c++) {
                    _mm512_store_pd(&p.exO[c][p0 & (p.exW - 1)], _mm512_mask_mov_pd(nz, in, f[c]));
                    _mm512_store_pd(&p.exO[c][p.exW + (p0 & (p.exW - 1))], _mm512_mask_xor_pd(nz, in, f[c], nz));
                }
                blk = addSlots<3>(p, acc, blk, p0 + 8);
                continue;
            }
            alignas(64) double ox[8], oy[8], oz[8];
            _mm512_store_pd(ox, f[0]);
            _mm512_store_pd(oy, f[1]);
            _mm512_store_pd(oz, f[2]);
            for (unsigned b = in; b; b &= b - 1) {
                const int l = __builtin_ctz(b), q = p0 + l, i = PI[q], j = PJ[q];
                p.fx[i] += ox[l];
                p.fy[i] += oy[l];
                p.fz[i] += oz[l];
                p.fx[j] -= ox[l];
                p.fy[j] -= oy[l];
                p.fz[j] -= oz[l];
            }
        }
        return;
    }
    constexpr int U = EXACT_STEP / 8;
    if (forces && geom[0].size() < (size_t) (np + EXACT_STEP - 1) / EXACT_STEP * EXACT_STEP)
        for (int c = 0; c < 6; c++)
            geom[c].resize((np + EXACT_STEP - 1) / EXACT_STEP * EXACT_STEP);
    for (int b0 = 0; b0 < np; b0 += EXACT_STEP) {
        __m512d d[U][6], r[2 * U], o[2 * U], sr[2 * U], T[2 * U], dT[2 * U];  // [2u]: i <- j, [2u + 1]: j <- i
        __m256i vi[U], vj[U];
        __mmask8 in[U];
        for (int u = 0; u < U; u++) {
            const int p0 = b0 + 8 * u;
            const __mmask8 valid = (__mmask8) ((1u << max(0, min(8, np - p0))) - 1);
            vi[u] = _mm256_maskz_loadu_epi32(valid, PI + p0);
            vj[u] = _mm256_maskz_loadu_epi32(valid, PJ + p0);
            __m512d xi, yi, zi, xj, yj, zj;
            alignas(32) int32_t ia[8], ja[8];
            if (useGath) {
                const __m256i ti = _mm256_mullo_epi32(vi[u], _mm256_set1_epi32(3));
                const __m256i tj = _mm256_mullo_epi32(vj[u], _mm256_set1_epi32(3));
                xi = _mm512_i32gather_pd(ti, P, 8);
                yi = _mm512_i32gather_pd(ti, P + 1, 8);
                zi = _mm512_i32gather_pd(ti, P + 2, 8);
                xj = _mm512_i32gather_pd(tj, P, 8);
                yj = _mm512_i32gather_pd(tj, P + 1, 8);
                zj = _mm512_i32gather_pd(tj, P + 2, 8);
            }
            else {
                _mm256_store_si256((__m256i*) ia, vi[u]);
                _mm256_store_si256((__m256i*) ja, vj[u]);
                load3x8<3>(P, ia, xi, yi, zi);
                load3x8<3>(P, ja, xj, yj, zj);
            }
            d[u][0] = _mm512_sub_pd(xj, xi);
            d[u][1] = _mm512_sub_pd(yj, yi);
            d[u][2] = _mm512_sub_pd(zj, zi);
            if (PER)
                minimumImage(d[u], L, iL);
            // r^2 = (dx*dx + dy*dy) + dz*dz, which GCC contracts into FMAs: r may be an ulp off Reference's
            const __m512d r2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(d[u][0], d[u][0]), _mm512_mul_pd(d[u][1], d[u][1])),
                                             _mm512_mul_pd(d[u][2], d[u][2]));
            r[2 * u] = r[2 * u + 1] = d[u][3] = _mm512_sqrt_pd(_mm512_mask_blend_pd(valid, one, r2));
            in[u] = CUT ? _mm512_mask_cmp_pd_mask(valid, d[u][3], rc, _CMP_LT_OQ) : valid;
            if (STATIC) {  // the excluded-pair list: parameters precomputed (SoA, padded to EXACT_STEP)
                o[2 * u] = _mm512_load_pd(&p.exP[0][p0]);
                sr[2 * u + 1] = _mm512_load_pd(&p.exP[1][p0]);
                o[2 * u + 1] = _mm512_load_pd(&p.exP[2][p0]);
                sr[2 * u] = _mm512_load_pd(&p.exP[3][p0]);
            }
            else if (useGath) {
                o[2 * u] = _mm512_i32gather_pd(vi[u], ORD, 8);
                sr[2 * u + 1] = _mm512_i32gather_pd(vi[u], SRD, 8);
                o[2 * u + 1] = _mm512_i32gather_pd(vj[u], ORD, 8);
                sr[2 * u] = _mm512_i32gather_pd(vj[u], SRD, 8);
            }
            else {
                __m512d unused;
                load3x8<4>(orSr.data(), ia, o[2 * u], sr[2 * u + 1], unused);
                load3x8<4>(orSr.data(), ja, o[2 * u + 1], sr[2 * u], unused);
            }
        }
        ivdw_pd<OBC, 2 * U>(r, o, sr, T, dT);
        for (int u = 0; u < U; u++) {
            const int p0 = b0 + 8 * u;
            d[u][4] = dT[2 * u];
            d[u][5] = dT[2 * u + 1];
            // neck: step((or_i+offset)+(or_j+offset)+neckCut-r)
            const __m512d thr = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(o[2 * u], offset), _mm512_add_pd(o[2 * u + 1], offset)), neckCut);
            const __mmask8 on = NECK ? _mm512_cmp_pd_mask(_mm512_sub_pd(thr, d[u][3]), _mm512_setzero_pd(), _CMP_GE_OQ) : 0;
            if (on) {
                __m256i kij = _mm256_setzero_si256(), kji = kij;
                if (!STATIC) {
                    const __m256i ri = _mm256_i32gather_epi32(RID, vi[u], 4), rj = _mm256_i32gather_epi32(RID, vj[u], 4);
                    kij = _mm256_add_epi32(ri, _mm256_mullo_epi32(nr, rj));
                    kji = _mm256_add_epi32(rj, _mm256_mullo_epi32(nr, ri));
                }
                auto neck = [&](__m256i k, int which, __m512d& t, __m512d& dt) {
                    const __m512d m0v = STATIC ? _mm512_load_pd(&p.exP[4 + 2 * which][p0]) : _mm512_i32gather_pd(k, M0, 8);
                    const __m512d d0v = STATIC ? _mm512_load_pd(&p.exP[5 + 2 * which][p0]) : _mm512_i32gather_pd(k, D0, 8);
                    const __m512d x = _mm512_sub_pd(d[u][3], d0v), x2 = _mm512_mul_pd(x, x), x4 = _mm512_mul_pd(x2, x2);
                    const __m512d den = _mm512_add_pd(_mm512_add_pd(one, _mm512_mul_pd(_mm512_set1_pd(100.0), x2)),
                                                      _mm512_mul_pd(_mm512_set1_pd(300000.0), _mm512_mul_pd(x4, x2)));
                    const __m512d iden = rcp_pd(den);
                    const __m512d val = _mm512_mul_pd(_mm512_mul_pd(ns, m0v), iden);
                    t = _mm512_mask_add_pd(t, on, t, val);
                    if (!forces)
                        return;
                    const __m512d num = _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(200.0), x),
                                                      _mm512_mul_pd(_mm512_set1_pd(1800000.0), _mm512_mul_pd(x4, x)));
                    dt = _mm512_mask_sub_pd(dt, on, dt, _mm512_mul_pd(_mm512_mul_pd(val, num), iden));
                };
                neck(kij, 0, T[2 * u], d[u][4]);
                neck(kji, 1, T[2 * u + 1], d[u][5]);
            }
            if (forces)
                for (int c = 0; c < 6; c++)
                    _mm512_store_pd(geom[c].data() + p0, d[u][c]);
            if (STATIC) {
                _mm512_store_pd(&p.exO[0][p0 & (p.exW - 1)], _mm512_mask_mov_pd(nz, in[u], T[2 * u]));
                _mm512_store_pd(&p.exO[0][p.exW + (p0 & (p.exW - 1))], _mm512_mask_mov_pd(nz, in[u], T[2 * u + 1]));
                continue;
            }
            alignas(64) double o1[8], o2[8];
            _mm512_store_pd(o1, T[2 * u]);
            _mm512_store_pd(o2, T[2 * u + 1]);
            for (unsigned b = in[u]; b; b &= b - 1) {
                const int l = __builtin_ctz(b), q = p0 + l;
                p.I[PI[q]] += o1[l];
                p.I[PJ[q]] += o2[l];
            }
        }
        if (STATIC)
            blk = addSlots<1>(p, acc, blk, b0 + EXACT_STEP);
    }
}

#define INSTANTIATE_MODEL(PER, CUT, NECK, OBC) \
    template void Avx512GBEngine::exactBatch<PER, CUT, NECK, OBC, false, false>(Part&, const int*, const int*, int, bool); \
    template void Avx512GBEngine::exactBatch<PER, CUT, NECK, OBC, false, true>(Part&, const int*, const int*, int, bool); \
    template void Avx512GBEngine::exactBatch<PER, CUT, NECK, OBC, true, false>(Part&, const int*, const int*, int, bool); \
    template void Avx512GBEngine::exactBatch<PER, CUT, NECK, OBC, true, true>(Part&, const int*, const int*, int, bool);
#ifndef FASTGB_BORN_MODELS  // the GBneck2 family; Avx512BornNoNeck.cpp instantiates the no-neck (OBC2) models
#define FASTGB_BORN_MODELS(PER, CUT) INSTANTIATE_MODEL(PER, CUT, true, false)
#define FASTGB_BORN_NECK true
#endif
#define INSTANTIATE_BORN(PER, CUT, DERIV) \
    template void Avx512GBEngine::bornPass<PER, CUT, FASTGB_BORN_NECK, DERIV>(Part&, const Tile*, const Tile*, uint16_t*, \
                                                                              float*, uint16_t*, uint8_t*);
#define INSTANTIATE(PER, CUT) \
    INSTANTIATE_BORN(PER, CUT, false) INSTANTIATE_BORN(PER, CUT, true) FASTGB_BORN_MODELS(PER, CUT)
FASTGB_GEOMETRIES(INSTANTIATE)
