// AVX-512 engine: per-System setup, the pass sequence of one evaluation, profiling (see Avx512Engine.h).
#include "Avx512Engine.h"
#include "Avx512Math.h"
#include "mt/Pool.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <x86intrin.h>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

// Tile costs for the thread split, in TSC cycles. Pass A (ICX fit over all tiles of pep64, pep128 and pep256 at rc 2.0,
// 1 thread): the tile's kind and its excluded pairs (~1/3 of them queue for exactBatch at 31 cycles each). Passes B +
// C (SPR fit, pep128 and pep256): pass A's row blocks with pairs of pass B (blocks bit b); one split for both keeps
// each tile's B -> C cache in one core's L2 (separate fitted B and C splits balanced better but ran slower).
static inline uint16_t costA(const Tile& t, bool plain, const uint16_t* excl) {
    int nx = 0;
    for (int k = 0; excl && k < CL; k++)
        nx += __builtin_popcount(excl[k]);
    return (uint16_t) (590 - 195 * plain + 130 * t.close - 100 * t.far4 + 50 * t.wrap - 100 * (t.ci == t.cj) +
                       (nx ? 45 + 13 * nx : 0));
}
// OBC2 SPR-fitted Pass A cost (in TSC): distinguishes close (+exactBatch slow queue), deg8, deg3, deg2, inner, plain.
static inline uint16_t costAOBC(const Tile& t, bool plain) {
    const int base = t.close ? 420 : (t.obcSeries == 2 ? 135 : (t.obcSeries == 1 ? 200 : 280));
    return (uint16_t) (base + (plain ? 0 : 30) - (t.inner ? 20 : 0) + (t.wrap ? 40 : 0));
}
uint16_t FastGB::costBC(const Tile& t, bool plain, unsigned blocks) {
    return (uint16_t) (128 - 21 * plain + 6 * t.close - 4 * t.far4 + 112 * __builtin_popcount(blocks & 15));
}
// OBC2 SPR-fitted Passes B + C cost (in TSC): reflects poly3 far-block Pass B and poly2/3/8 Pass C per active block.
uint16_t FastGB::costBCOBC(const Tile& t, bool plain, unsigned blocks) {
    const int nb = __builtin_popcount(blocks & 15);
    const int perBlk = t.close ? 175 : (t.obcSeries == 2 ? 114 : (t.obcSeries == 1 ? 128 : 158));
    const int base = (t.close ? 60 : 35) + (t.wrap ? 25 : 0) + (plain ? 0 : 10);
    return (uint16_t) (base + perBlk * nb);
}

Avx512GBEngine::Avx512GBEngine(const GBSetup& s) {
    st.init(s, 1);
    isIcx = isIcxCpu();
    const int n = st.n, nc = st.nc;
    nt = mt::threads();
    parts.resize(nt);
    for (int t = 0; t < nt; t++) {
        Part& p = parts[t];
        p.c0 = nc * t / nt;
        p.c1 = nc * (t + 1) / nt;
        p.nextCi[0] = p.c0;  // first build; then rebalance()
        p.nextCi[1] = p.c1;
        p.x0 = (int) (st.s.nbExceptions.size() * t / nt);
        p.x1 = (int) (st.s.nbExceptions.size() * (t + 1) / nt);
        for (AVec<double>* v : {&p.I, &p.dEdB, &p.fx, &p.fy, &p.fz})
            v->assign(st.npad, 0.0);
        p.qI.assign(16 * CL, 0);
        p.qJ.assign(16 * CL, 0);
    }
    B.assign(st.npad, 1.0);
    dBdI.assign(st.npad, 0.0);
    Bf.assign(st.npad, 1.0f);
    invBf.assign(st.npad, 1.0f);
    invBfM4L2.assign(st.npad, -0.25f * 1.4426950408889634f);
    dEdIf.assign(st.npad, 0.0f);
    KQ.assign(st.npad, 0.0f);
    KQg.assign(st.npad, 0.0f);
    sr2.assign(st.npad, 0.0f);
    sr3.assign(st.npad, 0.0f);
    for (int i = 0; i < n; i++) {
        KQ[i] = (float) (-st.s.gbConstant * st.s.charge[i]);
        KQg[i] = (float) (st.s.gbConstant * st.s.charge[i] * (st.epsIn - st.epsOutInv));
        const double sr = st.sr[i];
        sr2[i] = (float) (sr * sr);
        sr3[i] = (float) (sr * sr * sr);
    }
    // Fused nonbonded data: per-atom float parameters, exclusion bitmasks per (ci, cj - ci) band, exceptions.
    hasNB = st.s.hasNB;
    krfZero = st.s.krf == 0.0;
    nbCQ.assign(st.npad, 0.0f);
    nbQ.assign(st.npad, 0.0f);
    nbHS.assign(st.npad, 0.0f);
    nbSE.assign(st.npad, 0.0f);
    nbSE6.assign(st.npad, 0.0f);
    Bpad.assign(st.npad, 1.0);
    dEdId.assign(st.npad, 0.0);
    qd.assign(st.npad, 0.0);
    nbqd.assign(st.npad, 0.0);
    nbhsd.assign(st.npad, 0.0);
    nbsed.assign(st.npad, 0.0);
    orSr.assign(4 * st.npad, 0.0);
    const int ncPad = (nc + 15) / 16 * 16;
    ancW.assign(3 * ncPad, 0.0);
    cenf.assign(3 * ncPad, 0.0f);
    halff.assign(3 * ncPad, 0.0f);
    clOrPad.assign(ncPad, 0.0f);
    clSrPad.assign(ncPad, 0.0f);
    clF3Pad.assign(ncPad, 0.0f);
    clF2Pad.assign(ncPad, 0.0f);
    for (int c = 0; c < nc; c++) {
        clOrPad[c] = st.clOr[c];
        clSrPad[c] = st.clSr[c];
        clF3Pad[c] = st.clFar3[c];
        clF2Pad[c] = st.clFar2[c];
    }
    for (int i = 0; i < n; i++) {
        qd[i] = st.s.charge[i];
        orSr[4 * i] = st.s.offsetRadius[i];
        orSr[4 * i + 1] = st.s.scaledRadius[i];
    }
    exclW = -1;
    if (hasNB) {
        sameQ = true;
        for (int i = 0; i < n; i++) {
            nbQ[i] = (float) st.s.nbCharge[i];
            sameQ = sameQ && (nbQ[i] == st.q[i]);
            nbCQ[i] = (float) (st.s.coulomb * st.s.nbCharge[i]);
            nbHS[i] = (float) st.s.nbHalfSigma[i];
            nbSE[i] = (float) st.s.nbSqrtEps2[i];
            nbSE6[i] = (float) (6.0 * st.s.nbSqrtEps2[i]);
            nbqd[i] = st.s.nbCharge[i];
            nbhsd[i] = st.s.nbHalfSigma[i];
            nbsed[i] = st.s.nbSqrtEps2[i];
        }
        // Long-range exclusions (a disulfide, a cyclic bond) go to exclFar, so that they do not widen the band
        for (int i = 0; i < n; i++)
            for (int j : st.s.exclusions[i]) {
                const int ca = min(i, j) / CL, cb = max(i, j) / CL;
                if (cb - ca > 8)
                    exclFar.push_back((uint64_t) ca << 32 | cb);
                else
                    exclW = max(exclW, cb - ca);
            }
        sort(exclFar.begin(), exclFar.end());
        exclFar.erase(unique(exclFar.begin(), exclFar.end()), exclFar.end());
        exclBand.assign(((size_t) st.nc * (exclW + 1) + exclFar.size()) * CL, 0);
        exclNonEmpty.assign((size_t) st.nc * (exclW + 1), 0);
        for (int i = 0; i < n; i++)
            for (int j : st.s.exclusions[i]) {
                const int a = min(i, j), b = max(i, j), ca = a / CL, cb = b / CL;
                if (cb - ca <= exclW)
                    exclNonEmpty[(size_t) ca * (exclW + 1) + (cb - ca)] = 1;
                exclRows(ca, cb)[a % CL] |= (uint16_t) (1u << (b % CL));
                if (ca == cb)
                    exclRows(ca, ca)[b % CL] |= (uint16_t) (1u << (a % CL));
            }
        const int nx = (int) st.s.nbExceptions.size(), nx8 = (nx + 7) / 8 * 8;
        nbxI.assign(nx8, 0);
        nbxJ.assign(nx8, 0);
        nbxSig.assign(nx8, 0.0);
        nbxEps4.assign(nx8, 0.0);
        nbxCQQ.assign(nx8, 0.0);
        for (int x = 0; x < nx; x++) {
            const GBSetup::Exception& e = st.s.nbExceptions[x];
            nbxI[x] = e.i;
            nbxJ[x] = e.j;
            nbxSig[x] = e.sigma;
            nbxEps4[x] = e.eps4;
            nbxCQQ[x] = st.s.coulomb * e.chargeProd;
        }
    }
    // GBneck2 family: the excluded pairs' Born terms in exactBatch() from a static list. OBC: in the tiles (the series
    // where valid, else exactBatch()'s queue), 2-5 % faster per step at rc 2.0 (P round 1).
    exclLoop = hasNB && st.s.neck && (exclW >= 0 || !exclFar.empty()) && !getenv("FASTGB_NO_EXCL_LOOP");
    vector<int> exPairI, exPairJ;  // unique excluded pairs (i < j), split among the threads
    if (exclLoop)
        for (int i = 0; i < n; i++)
            for (int j : st.s.exclusions[i])
                if (i < j && (exPairI.empty() || exPairI.back() != i || exPairJ.back() != j)) {
                    exPairI.push_back(i);
                    exPairJ.push_back(j);
                }
    for (int t = 0; t < nt; t++) {  // static parameters of the excluded pairs: or_i, sr_i, or_j, sr_j, m0(i,j), d0(i,j), m0(j,i), d0(j,i)
        Part& p = parts[t];
        p.exI.assign(exPairI.begin() + exPairI.size() * t / nt, exPairI.begin() + exPairI.size() * (t + 1) / nt);
        p.exJ.assign(exPairJ.begin() + exPairJ.size() * t / nt, exPairJ.begin() + exPairJ.size() * (t + 1) / nt);
        const size_t np8 = (p.exI.size() + EXACT_STEP - 1) / EXACT_STEP * EXACT_STEP;
        for (auto& v : p.exP)
            v.assign(np8, 0.0);
        const GBSetup& g = st.s;
        for (size_t q = 0; q < p.exI.size(); q++) {
            const int i = p.exI[q], j = p.exJ[q];
            const int kij = g.radiusIndex[i] + g.numRadii * g.radiusIndex[j], kji = g.radiusIndex[j] + g.numRadii * g.radiusIndex[i];
            p.exP[0][q] = g.offsetRadius[i];
            p.exP[1][q] = g.scaledRadius[i];
            p.exP[2][q] = g.offsetRadius[j];
            p.exP[3][q] = g.scaledRadius[j];
            p.exP[4][q] = g.m0[kij];
            p.exP[5][q] = g.d0[kij];
            p.exP[6][q] = g.m0[kji];
            p.exP[7][q] = g.d0[kji];
        }
        for (size_t q = p.exI.size(); q < np8; q++)
            p.exP[0][q] = p.exP[2][q] = 1.0;
        vector<vector<int>> terms(n);  // per atom 2 q (its pair q as atom i) or 2 q + 1 (as atom j), in pair order
        for (size_t q = 0; q < p.exI.size(); q++) {
            terms[p.exI[q]].push_back(2 * (int) q);
            terms[p.exJ[q]].push_back(2 * (int) q + 1);
        }
        p.exA0 = p.exI.empty() ? 0 : p.exI.front() / 8 * 8;
        const int a1 = p.exI.empty() ? 0 : *max_element(p.exJ.begin(), p.exJ.end()) + 1;
        p.exRow.assign(1, 0);
        int span = 0;  // the most pairs from a block's first to its last (exReady)
        for (int a0 = p.exA0, ready = 0; a0 < a1; a0 += 8) {
            int first = INT_MAX;
            size_t rows = 0;
            for (int a = a0; a < min(a0 + 8, n); a++) {
                rows = max(rows, terms[a].size());
                for (int x : terms[a]) {
                    ready = max(ready, x / 2 + 1);
                    first = min(first, x / 2);
                }
            }
            for (size_t k = 0; k < rows; k++)
                for (int a = a0; a < a0 + 8; a++)
                    p.exSlot.push_back(a < n && k < terms[a].size() ? terms[a][k] : -1);
            p.exRow.push_back(p.exRow.back() + (int) rows);
            p.exReady.push_back(ready);
            span = max(span, ready - first);
        }
        p.exW = EXACT_STEP;  // a power of 2 >= span + EXACT_STEP: blocks are added at most EXACT_STEP pairs late
        while (p.exW < span + EXACT_STEP)
            p.exW *= 2;
        for (int32_t& x : p.exSlot)
            x = x < 0 ? 2 * p.exW : x % 2 * p.exW + x / 2 % p.exW;
        for (AVec<double>& v : p.exO)
            v.assign(2 * p.exW + 8, -0.0);
    }
    // Neck tables as 16-entry vectors per radius index a: row[a][b] = table(a, b) (= value(x=a, y=b)),
    // col[a][b] = table(b, a). T(i<-j) uses table(ri_i, ri_j) = row[ri_i][ri_j]; T(j<-i) uses col[ri_i][ri_j].
    useGather = st.s.numRadii > CL;
    const int nr = st.s.numRadii, rows = useGather ? 1 : nr;
    rowM0.assign(rows * CL, 0.0f);
    rowD0.assign(rows * CL, 0.0f);
    colM0.assign(rows * CL, 0.0f);
    colD0.assign(rows * CL, 0.0f);
    if (!useGather)
        for (int a = 0; a < nr; a++)
            for (int b = 0; b < nr; b++) {
                rowM0[a * CL + b] = (float) st.s.m0[a + nr * b];
                rowD0[a * CL + b] = (float) st.s.d0[a + nr * b];
                colM0[a * CL + b] = (float) st.s.m0[b + nr * a];
                colD0[a * CL + b] = (float) st.s.d0[b + nr * a];
            }
}

// Exact nearbyint(x / L) -> x - L * rint(x / L) in AVX-512 without vdivpd except near half-integer boundaries.
static inline __m512d rintImage(__m512d x, __m512d L, __m512d iL) {
    const int R = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    const __m512d half = _mm512_set1_pd(0.5), eps = _mm512_set1_pd(0x1p-45);
    const __m512d t = _mm512_mul_pd(x, iL);
    const __m512d frac = _mm512_reduce_pd(_mm512_add_pd(t, half), R);
    const __mmask8 near = _mm512_cmp_pd_mask(_mm512_abs_pd(frac), _mm512_fmadd_pd(_mm512_abs_pd(t), eps, eps), _CMP_LE_OQ);
    __m512d k = _mm512_roundscale_pd(t, R);
    if (__builtin_expect(near != 0, 0))
        k = _mm512_roundscale_pd(_mm512_div_pd(x, L), R);
    return _mm512_fnmadd_pd(L, k, x);
}

template <bool PER>
void Avx512GBEngine::imageAvx512(int c0, int c1, bool needDouble) {
    const int nc = st.nc, n = st.n;
    const double* P = reinterpret_cast<const double*>(sp.exact.pos->data());
    const __m512d vL[3] = {_mm512_set1_pd(sp.L[0]), _mm512_set1_pd(sp.L[1]), _mm512_set1_pd(sp.L[2])};
    const __m512d viL[3] = {_mm512_set1_pd(1.0 / sp.L[0]), _mm512_set1_pd(1.0 / sp.L[1]), _mm512_set1_pd(1.0 / sp.L[2])};
    const __m512d zero = _mm512_setzero_pd();
    const __m256i stride3 = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    for (int c = c0; c < c1; c++) {
        const int first = c * CL;
        const double ax = P[3 * first], ay = P[3 * first + 1], az = P[3 * first + 2];
        const __m512d vax = _mm512_set1_pd(ax), vay = _mm512_set1_pd(ay), vaz = _mm512_set1_pd(az);
        __m512d mn0 = zero, mx0 = zero, mn1 = zero, mx1 = zero, mn2 = zero, mx2 = zero;
        for (int h = 0; h < 2; h++) {
            const int base = first + 8 * h;
            const int cnt = std::clamp(n - base, 0, 8);
            const __mmask8 vm = (__mmask8) ((1u << cnt) - 1);
            __m512d dx, dy, dz;
            if (cnt == 0) {
                dx = dy = dz = zero;
            }
            else if (!isIcx && cnt == 8) {
                const double* pb = P + 3 * base;
                dx = _mm512_sub_pd(_mm512_i32gather_pd(stride3, pb, 8), vax);
                dy = _mm512_sub_pd(_mm512_i32gather_pd(stride3, pb + 1, 8), vay);
                dz = _mm512_sub_pd(_mm512_i32gather_pd(stride3, pb + 2, 8), vaz);
            }
            else {
                alignas(64) double bx[8] = {}, by[8] = {}, bz[8] = {};
                for (int l = 0; l < cnt; l++) {
                    bx[l] = P[3 * (base + l)] - ax;
                    by[l] = P[3 * (base + l) + 1] - ay;
                    bz[l] = P[3 * (base + l) + 2] - az;
                }
                dx = _mm512_load_pd(bx);
                dy = _mm512_load_pd(by);
                dz = _mm512_load_pd(bz);
            }
            if constexpr (PER) {
                dx = _mm512_maskz_mov_pd(vm, rintImage(dx, vL[0], viL[0]));
                dy = _mm512_maskz_mov_pd(vm, rintImage(dy, vL[1], viL[1]));
                dz = _mm512_maskz_mov_pd(vm, rintImage(dz, vL[2], viL[2]));
            }
            mn0 = _mm512_min_pd(mn0, dx); mx0 = _mm512_max_pd(mx0, dx);
            mn1 = _mm512_min_pd(mn1, dy); mx1 = _mm512_max_pd(mx1, dy);
            mn2 = _mm512_min_pd(mn2, dz); mx2 = _mm512_max_pd(mx2, dz);
            _mm256_storeu_ps(&sp.xf[base], _mm512_cvtpd_ps(dx));
            _mm256_storeu_ps(&sp.yf[base], _mm512_cvtpd_ps(dy));
            _mm256_storeu_ps(&sp.zf[base], _mm512_cvtpd_ps(dz));
            if (needDouble) {
                _mm512_storeu_pd(&sp.xd[base], dx);
                _mm512_storeu_pd(&sp.yd[base], dy);
                _mm512_storeu_pd(&sp.zd[base], dz);
            }
        }
        const double mnx = _mm512_reduce_min_pd(mn0), mxx = _mm512_reduce_max_pd(mx0);
        const double mny = _mm512_reduce_min_pd(mn1), mxy = _mm512_reduce_max_pd(mx1);
        const double mnz = _mm512_reduce_min_pd(mn2), mxz = _mm512_reduce_max_pd(mx2);
        sp.anchor[c] = ax; sp.anchor[nc + c] = ay; sp.anchor[2 * nc + c] = az;
        sp.cen[c] = 0.5 * (mnx + mxx); sp.cen[nc + c] = 0.5 * (mny + mxy); sp.cen[2 * nc + c] = 0.5 * (mnz + mxz);
        sp.half[c] = 0.5 * (mxx - mnx); sp.half[nc + c] = 0.5 * (mxy - mny); sp.half[2 * nc + c] = 0.5 * (mxz - mnz);
        const int ncPad = (int) clOrPad.size();
        if constexpr (PER) {
            auto wrap1 = [](double a, double L) { return a - L * std::rint(a / L); };
            ancW[c] = wrap1(ax, sp.L[0]);
            ancW[ncPad + c] = wrap1(ay, sp.L[1]);
            ancW[2 * ncPad + c] = wrap1(az, sp.L[2]);
            cenf[c] = (float) sp.cen[c]; cenf[ncPad + c] = (float) sp.cen[nc + c]; cenf[2 * ncPad + c] = (float) sp.cen[2 * nc + c];
            halff[c] = (float) sp.half[c]; halff[ncPad + c] = (float) sp.half[nc + c]; halff[2 * ncPad + c] = (float) sp.half[2 * nc + c];
        }
    }
}

template <bool PER, bool CUT>
size_t Avx512GBEngine::buildAvx512(Part& p) {
    const int nc = st.nc;
    p.tiles.clear();
    for (int b = 0; b < 6; b++)
        p.buck[b].resize(nc);
    size_t pairs = 0;
    // Fast 16-wide float path for normal periodic boxes (wrapped anchors in [-L/2, L/2]: float error < 6e-6 nm << 1.1e-3 margin)
    if constexpr (PER && CUT) {
        if (sp.L[0] < 100.0 && sp.L[1] < 100.0 && sp.L[2] < 100.0) {
            const int ncPad = (int) clOrPad.size();
            const double* __restrict anc = ancW.data();
            const float* __restrict cen = cenf.data();
            const float* __restrict hlf = halff.data();
            const float* __restrict clOr = clOrPad.data();
            const float* __restrict clSr = clSrPad.data();
            const float* __restrict clF3 = clF3Pad.data();
            const float* __restrict clF2 = clF2Pad.data();
            const int R = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
            const __m512d dL0 = _mm512_set1_pd(sp.L[0]), dL1 = _mm512_set1_pd(sp.L[1]), dL2 = _mm512_set1_pd(sp.L[2]);
            const __m512d diL0 = _mm512_set1_pd(1.0 / sp.L[0]), diL1 = _mm512_set1_pd(1.0 / sp.L[1]), diL2 = _mm512_set1_pd(1.0 / sp.L[2]);
            const __m512 vL0 = set1(sp.Lf[0]), vL1 = set1(sp.Lf[1]), vL2 = set1(sp.Lf[2]);
            const __m512 viL0 = set1(sp.invLf[0]), viL1 = set1(sp.invLf[1]), viL2 = set1(sp.invLf[2]);
            const __m512 hLm0 = set1(0.5f * (1.0f - 2e-5f) * sp.Lf[0]);
            const __m512 hLm1 = set1(0.5f * (1.0f - 2e-5f) * sp.Lf[1]);
            const __m512 hLm2 = set1(0.5f * (1.0f - 2e-5f) * sp.Lf[2]);
            const float rc = (float) (st.s.cutoff + 1.1e-3);
            const float rcIn = std::max(0.0f, (float) (st.s.cutoff - 2.0e-3));
            const __m512 vrc2 = set1(rc * rc), vrcIn2 = set1(rcIn * rcIn), zero = _mm512_setzero_ps();
            const __m512 two = set1(2.0f), f1001 = set1(1.001f), fmarg = set1(1.2e-3f);
            auto sh16 = [&](const double* a, double ai, __m512d dL, __m512d diL, int cj0, __mmask16 vm) {
                const __m512d vai = _mm512_set1_pd(ai);
                __m512d lo = _mm512_sub_pd(_mm512_maskz_loadu_pd((__mmask8) (vm & 0xFF), a + cj0), vai);
                __m512d hi = _mm512_sub_pd(_mm512_maskz_loadu_pd((__mmask8) (vm >> 8), a + cj0 + 8), vai);
                lo = _mm512_fnmadd_pd(_mm512_roundscale_pd(_mm512_mul_pd(lo, diL), R), dL, lo);
                hi = _mm512_fnmadd_pd(_mm512_roundscale_pd(_mm512_mul_pd(hi, diL), R), dL, hi);
                return _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(lo)), _mm512_cvtpd_ps(hi), 1);
            };
            for (int ci = p.ci0; ci < p.ci1; ci++) {
                Tile* bp[6] = {p.buck[0].data(), p.buck[1].data(), p.buck[2].data(),
                               p.buck[3].data(), p.buck[4].data(), p.buck[5].data()};
                const double ai0 = anc[ci], ai1 = anc[ncPad + ci], ai2 = anc[2 * ncPad + ci];
                const __m512 ci0 = set1(cen[ci]), ci1 = set1(cen[ncPad + ci]), ci2 = set1(cen[2 * ncPad + ci]);
                const __m512 hi0 = set1(hlf[ci]), hi1 = set1(hlf[ncPad + ci]), hi2 = set1(hlf[2 * ncPad + ci]);
                const __m512 ori = set1(clOr[ci]), sri = set1(clSr[ci]), f3i = set1(clF3[ci]), f2i = set1(clF2[ci]);
                for (int cj0 = ci; cj0 < nc; cj0 += 16) {
                    const int cnt = std::min(16, nc - cj0);
                    const __mmask16 vm = (__mmask16) ((1u << cnt) - 1);
                    const __m512 sh0 = sh16(anc, ai0, dL0, diL0, cj0, vm);
                    const __m512 sh1 = sh16(anc + ncPad, ai1, dL1, diL1, cj0, vm);
                    const __m512 sh2 = sh16(anc + 2 * ncPad, ai2, dL2, diL2, cj0, vm);
                    __m512 dc0 = _mm512_sub_ps(_mm512_add_ps(sh0, _mm512_maskz_loadu_ps(vm, cen + cj0)), ci0);
                    __m512 dc1 = _mm512_sub_ps(_mm512_add_ps(sh1, _mm512_maskz_loadu_ps(vm, cen + ncPad + cj0)), ci1);
                    __m512 dc2 = _mm512_sub_ps(_mm512_add_ps(sh2, _mm512_maskz_loadu_ps(vm, cen + 2 * ncPad + cj0)), ci2);
                    dc0 = _mm512_fnmadd_ps(_mm512_roundscale_ps(_mm512_mul_ps(dc0, viL0), R), vL0, dc0);
                    dc1 = _mm512_fnmadd_ps(_mm512_roundscale_ps(_mm512_mul_ps(dc1, viL1), R), vL1, dc1);
                    dc2 = _mm512_fnmadd_ps(_mm512_roundscale_ps(_mm512_mul_ps(dc2, viL2), R), vL2, dc2);
                    const __m512 hs0 = _mm512_add_ps(hi0, _mm512_maskz_loadu_ps(vm, hlf + cj0));
                    const __m512 hs1 = _mm512_add_ps(hi1, _mm512_maskz_loadu_ps(vm, hlf + ncPad + cj0));
                    const __m512 hs2 = _mm512_add_ps(hi2, _mm512_maskz_loadu_ps(vm, hlf + 2 * ncPad + cj0));
                    const __m512 a0 = _mm512_abs_ps(dc0), a1 = _mm512_abs_ps(dc1), a2 = _mm512_abs_ps(dc2);
                    const __m512 g0 = _mm512_max_ps(zero, _mm512_sub_ps(a0, hs0));
                    const __m512 g1 = _mm512_max_ps(zero, _mm512_sub_ps(a1, hs1));
                    const __m512 g2 = _mm512_max_ps(zero, _mm512_sub_ps(a2, hs2));
                    const __m512 gap2 = _mm512_fmadd_ps(g2, g2, _mm512_fmadd_ps(g1, g1, _mm512_mul_ps(g0, g0)));
                    __mmask16 in = _mm512_mask_cmp_ps_mask(vm, gap2, vrc2, _CMP_LT_OQ);
                    if (cj0 == ci)
                        in |= 1;
                    if (!in)
                        continue;
                    const __m512 d0 = _mm512_add_ps(a0, hs0), d1 = _mm512_add_ps(a1, hs1), d2 = _mm512_add_ps(a2, hs2);
                    const __mmask16 wm = _mm512_mask_cmp_ps_mask(in, d0, hLm0, _CMP_GE_OQ)
                                       | _mm512_mask_cmp_ps_mask(in, d1, hLm1, _CMP_GE_OQ)
                                       | _mm512_mask_cmp_ps_mask(in, d2, hLm2, _CMP_GE_OQ);
                    const __m512 dmax2 = _mm512_fmadd_ps(d2, d2, _mm512_fmadd_ps(d1, d1, _mm512_mul_ps(d0, d0)));
                    __mmask16 mInner = _mm512_mask_cmp_ps_mask((__mmask16) (in & ~wm), dmax2, vrcIn2, _CMP_LT_OQ);
                    if (cj0 == ci)
                        mInner &= (__mmask16) ~1;
                    // Vectorized class masks for all 16 lanes
                    const __m512 srj = _mm512_maskz_loadu_ps(vm, clSr + cj0);
                    const __m512 orj = _mm512_maskz_loadu_ps(vm, clOr + cj0);
                    const __m512 rc1 = _mm512_max_ps(_mm512_add_ps(ori, srj), _mm512_add_ps(orj, sri));
                    const __m512 rClose = _mm512_fmadd_ps(_mm512_max_ps(rc1, _mm512_mul_ps(two, _mm512_max_ps(sri, srj))), f1001, fmarg);
                    const __mmask16 mClose = _mm512_mask_cmp_ps_mask(in, gap2, _mm512_mul_ps(rClose, rClose), _CMP_LT_OQ);
                    const __mmask16 notClose = (__mmask16) (in & ~mClose);
                    const __m512 rF2 = _mm512_max_ps(f2i, _mm512_maskz_loadu_ps(vm, clF2 + cj0));
                    const __mmask16 mF2 = _mm512_mask_cmp_ps_mask(notClose, gap2, _mm512_mul_ps(rF2, rF2), _CMP_GE_OQ);
                    const __m512 rF3 = _mm512_max_ps(f3i, _mm512_maskz_loadu_ps(vm, clF3 + cj0));
                    const __mmask16 mF3 = _mm512_mask_cmp_ps_mask((__mmask16) (notClose & ~mF2), gap2, _mm512_mul_ps(rF3, rF3), _CMP_GE_OQ);
                    alignas(64) float sx16[16], sy16[16], sz16[16];
                    _mm512_store_ps(sx16, sh0);
                    _mm512_store_ps(sy16, sh1);
                    _mm512_store_ps(sz16, sh2);
                    const auto emit = [&](unsigned mask, int buck, uint8_t clsClose, uint8_t clsFar4, uint8_t clsSer) {
                        Tile* dst = bp[buck];
                        for (; mask; mask &= mask - 1) {
                            const int l = __builtin_ctz(mask);
                            dst->ci = ci;
                            dst->cj = cj0 + l;
                            dst->sx = sx16[l];
                            dst->sy = sy16[l];
                            dst->sz = sz16[l];
                            dst->neck = 0;
                            dst->close = clsClose;
                            dst->far4 = clsFar4;
                            dst->wrap = (wm >> l) & 1;
                            dst->obcSeries = clsSer;
                            dst->inner = (mInner >> l) & 1;
                            dst++;
                        }
                        bp[buck] = dst;
                    };
                    const __mmask16 mDeg8 = (__mmask16) (notClose & ~mF2 & ~mF3);
                    emit(mClose & mInner, 0, 1, 0, 0);
                    emit(mClose & ~mInner, 1, 1, 0, 0);
                    emit(mDeg8 & mInner, 2, 0, 0, 0);
                    emit(mDeg8 & ~mInner, 3, 0, 0, 0);
                    emit(mF3, 4, 0, 1, 1);
                    emit(mF2, 5, 0, 1, 2);
                    pairs += (size_t) __builtin_popcount(in) * (CL * CL) - (cj0 == ci ? CL * (CL + 1) / 2 : 0);
                }
                for (int b = 0; b < 6; b++)
                    p.tiles.insert(p.tiles.end(), p.buck[b].data(), bp[b]);
            }
            return pairs;
        }
    }
    const double* __restrict anc = sp.anchor.data();
    const double* __restrict cen = sp.cen.data();
    const double* __restrict hlf = sp.half.data();
    const float* __restrict clOr = st.clOr.data();
    const float* __restrict clSr = st.clSr.data();
    const float* __restrict clF3 = st.clFar3.data();
    const float* __restrict clF2 = st.clFar2.data();
    const double margin = 1e-3;
    const double rc = CUT ? st.s.cutoff + margin : INFINITY;
    const __m512d vrc2 = _mm512_set1_pd(rc * rc), zero = _mm512_setzero_pd();
    const __m512d vL[3] = {_mm512_set1_pd(sp.L[0]), _mm512_set1_pd(sp.L[1]), _mm512_set1_pd(sp.L[2])};
    const __m512d viL[3] = {_mm512_set1_pd(1.0 / sp.L[0]), _mm512_set1_pd(1.0 / sp.L[1]), _mm512_set1_pd(1.0 / sp.L[2])};
    const __m512d halfLm[3] = {_mm512_set1_pd(0.5 * (1.0 - 1e-5) * sp.L[0]),
                               _mm512_set1_pd(0.5 * (1.0 - 1e-5) * sp.L[1]),
                               _mm512_set1_pd(0.5 * (1.0 - 1e-5) * sp.L[2])};
    for (int ci = p.ci0; ci < p.ci1; ci++) {
        Tile* bp[4] = {p.buck[0].data(), p.buck[1].data(), p.buck[2].data(), p.buck[3].data()};
        const __m512d ai0 = _mm512_set1_pd(anc[ci]), ai1 = _mm512_set1_pd(anc[nc + ci]), ai2 = _mm512_set1_pd(anc[2 * nc + ci]);
        const __m512d ci0 = _mm512_set1_pd(cen[ci]), ci1 = _mm512_set1_pd(cen[nc + ci]), ci2 = _mm512_set1_pd(cen[2 * nc + ci]);
        const __m512d hi0 = _mm512_set1_pd(hlf[ci]), hi1 = _mm512_set1_pd(hlf[nc + ci]), hi2 = _mm512_set1_pd(hlf[2 * nc + ci]);
        const float ori = clOr[ci], sri = clSr[ci], f3i = clF3[ci], f2i = clF2[ci];
        for (int cj0 = ci; cj0 < nc; cj0 += 8) {
            const int cnt = std::min(8, nc - cj0);
            const __mmask8 vm = (__mmask8) ((1u << cnt) - 1);
            __m512d sh0 = _mm512_sub_pd(_mm512_maskz_loadu_pd(vm, anc + cj0), ai0);
            __m512d sh1 = _mm512_sub_pd(_mm512_maskz_loadu_pd(vm, anc + nc + cj0), ai1);
            __m512d sh2 = _mm512_sub_pd(_mm512_maskz_loadu_pd(vm, anc + 2 * nc + cj0), ai2);
            if constexpr (PER) {
                sh0 = rintImage(sh0, vL[0], viL[0]);
                sh1 = rintImage(sh1, vL[1], viL[1]);
                sh2 = rintImage(sh2, vL[2], viL[2]);
            }
            __m512d dc0 = _mm512_sub_pd(_mm512_add_pd(sh0, _mm512_maskz_loadu_pd(vm, cen + cj0)), ci0);
            __m512d dc1 = _mm512_sub_pd(_mm512_add_pd(sh1, _mm512_maskz_loadu_pd(vm, cen + nc + cj0)), ci1);
            __m512d dc2 = _mm512_sub_pd(_mm512_add_pd(sh2, _mm512_maskz_loadu_pd(vm, cen + 2 * nc + cj0)), ci2);
            if constexpr (PER) {
                dc0 = rintImage(dc0, vL[0], viL[0]);
                dc1 = rintImage(dc1, vL[1], viL[1]);
                dc2 = rintImage(dc2, vL[2], viL[2]);
            }
            const __m512d hs0 = _mm512_add_pd(hi0, _mm512_maskz_loadu_pd(vm, hlf + cj0));
            const __m512d hs1 = _mm512_add_pd(hi1, _mm512_maskz_loadu_pd(vm, hlf + nc + cj0));
            const __m512d hs2 = _mm512_add_pd(hi2, _mm512_maskz_loadu_pd(vm, hlf + 2 * nc + cj0));
            const __m512d a0 = _mm512_abs_pd(dc0), a1 = _mm512_abs_pd(dc1), a2 = _mm512_abs_pd(dc2);
            const __m512d g0 = _mm512_max_pd(zero, _mm512_sub_pd(a0, hs0));
            const __m512d g1 = _mm512_max_pd(zero, _mm512_sub_pd(a1, hs1));
            const __m512d g2 = _mm512_max_pd(zero, _mm512_sub_pd(a2, hs2));
            const __m512d gap2 = _mm512_fmadd_pd(g2, g2, _mm512_fmadd_pd(g1, g1, _mm512_mul_pd(g0, g0)));
            __mmask8 in = CUT ? _mm512_mask_cmp_pd_mask(vm, gap2, vrc2, _CMP_LT_OQ) : vm;
            if (cj0 == ci)
                in |= 1;
            if (!in)
                continue;
            __mmask8 wm = 0;
            if constexpr (PER) {
                wm = _mm512_mask_cmp_pd_mask(in, _mm512_add_pd(a0, hs0), halfLm[0], _CMP_GE_OQ)
                   | _mm512_mask_cmp_pd_mask(in, _mm512_add_pd(a1, hs1), halfLm[1], _CMP_GE_OQ)
                   | _mm512_mask_cmp_pd_mask(in, _mm512_add_pd(a2, hs2), halfLm[2], _CMP_GE_OQ);
            }
            alignas(32) float sx8[8], sy8[8], sz8[8];
            alignas(64) double g2_8[8];
            _mm256_store_ps(sx8, _mm512_cvtpd_ps(sh0));
            _mm256_store_ps(sy8, _mm512_cvtpd_ps(sh1));
            _mm256_store_ps(sz8, _mm512_cvtpd_ps(sh2));
            _mm512_store_pd(g2_8, gap2);
            for (unsigned m = in; m; m &= m - 1) {
                const int l = __builtin_ctz(m), cj = cj0 + l;
                const double g2v = g2_8[l];
                const float srj = clSr[cj], s = std::max(sri, srj);
                const double rClose = std::max(std::max(ori + srj, clOr[cj] + sri), 2.0f * s) * 1.001f + 1e-4f + margin;
                Tile t;
                t.ci = ci;
                t.cj = cj;
                t.sx = sx8[l];
                t.sy = sy8[l];
                t.sz = sz8[l];
                t.neck = 0;
                t.wrap = (wm >> l) & 1;
                t.inner = 0;
                if (g2v < rClose * rClose) {
                    t.close = 1; t.far4 = 0; t.obcSeries = 0;
                    *bp[0]++ = t;
                }
                else {
                    t.close = 0;
                    const double rF2 = std::max(f2i, clF2[cj]);
                    if (g2v >= rF2 * rF2) {
                        t.far4 = 1; t.obcSeries = 2;
                        *bp[3]++ = t;
                    }
                    else {
                        const double rF3 = std::max(f3i, clF3[cj]);
                        if (g2v >= rF3 * rF3) {
                            t.far4 = 1; t.obcSeries = 1;
                            *bp[2]++ = t;
                        }
                        else {
                            t.far4 = 0; t.obcSeries = 0;
                            *bp[1]++ = t;
                        }
                    }
                }
                pairs += ci == cj ? CL * (CL - 1) / 2 : CL * CL;
            }
        }
        for (int b = 0; b < 4; b++)
            p.tiles.insert(p.tiles.end(), p.buck[b].data(), bp[b]);
    }
    return pairs;
}

template <bool PER, bool CUT, bool NECK, bool OBC>
void Avx512GBEngine::runPasses(int t, vector<Vec3>& forces, bool includeForces, bool includeEnergy) {
    Part& p = parts[t];
    AVec<double> &I = parts[0].I, &dEdB = parts[0].dEdB, &fx = parts[0].fx, &fy = parts[0].fy, &fz = parts[0].fz;
    const int n = st.n, a0 = p.c0 * CL, a1 = min(p.c1 * CL, n);
    const GBSetup& s = st.s;
    const bool timed = prof && t == 0;
    const uint64_t run0 = prof ? __rdtsc() : 0;
    p.ci0 = p.nextCi[0];
    p.ci1 = p.nextCi[1];
    if constexpr (!NECK)
        imageAvx512<PER>(p.c0, p.c1, includeEnergy);
    else
        sp.image(st, p.c0, p.c1);
    mt::barrier(nt);
    const uint64_t build0 = __rdtsc();
    if constexpr (!NECK)
        p.pairs = buildAvx512<PER, CUT>(p);
    else
        p.pairs = sp.build(st, p.ci0, p.ci1, p.tiles, p.shift, p.gap2);
    p.rows[0].resize(p.tiles.size());
    p.rows[1].resize(p.tiles.size());
    p.sum[0] = 0;
    for (size_t k = 0; k < p.tiles.size() && nt > 1; k++) {  // the costs only split the work
        const Tile& tk = p.tiles[k];
        const uint16_t* excl = hasNB ? exclRows(tk.ci, tk.cj) : nullptr;
        const bool plain = plainTile(tk, excl);
        p.sum[0] += p.rows[0][k] = NECK ? costA(tk, plain, excl) : costAOBC(tk, plain);
    }
    p.buildCyc = __rdtsc() - build0;
    // Pass A keeps each tile row's pair mask and 1/r for passes B and C (see bornPass; 1 KB per tile, a gain also when
    // it streams from memory)
    if (p.masks.size() < p.tiles.size() * 3 * CL) {
        p.cache.resize(p.tiles.size() * CL * CL);
        p.masks.resize(p.tiles.size() * 3 * CL);
        p.blocks.resize(p.tiles.size());
    }
    mt::barrier(nt);
    rebalance(t);
    share(t, 0);
    const uint64_t t1 = timed ? __rdtsc() : 0;
    fill(p.I.begin(), p.I.end(), 0.0);
    p.qn = 0;  // pass C consumes pass A's queue: exactBatch() keeps each queued pair's terms by its queue index
    p.sum[1] = 0;
    for (const Part::Seg& g : p.seg[0]) {
        Part& o = parts[g.q];
        const Tile *ta = o.tiles.data() + g.k0, *tb = o.tiles.data() + g.k1;
        bornPass<PER, CUT, NECK, false>(p, ta, tb, o.rows[1].data() + g.k0, &o.cache[g.k0 * CL * CL],
                                        &o.masks[g.k0 * 3 * CL], &o.blocks[g.k0]);
        for (int k = g.k0; k < g.k1; k++)
            p.sum[1] += o.rows[1][k];
    }
    if (exclLoop)
        exactBatch<PER, CUT, NECK, OBC, false, true>(p, p.exI.data(), p.exJ.data(), (int) p.exI.size(), includeForces);
    exactBatch<PER, CUT, NECK, OBC, false, false>(p, p.qI.data(), p.qJ.data(), p.qn, includeForces);
    mt::barrier(nt);
    share(t, 1);
    const uint64_t t2 = timed ? __rdtsc() : 0;
    for (int q = 1; q < nt; q++)
        for (int i = a0; i < a1; i++)
            I[i] += parts[q].I[i];
    // Per atom (double), 8 atoms per vector, written as the one-atom expressions (same roundings), tanh_pd (libm's tanh)
    // and libm's exp per lane: Born radii, self + SA energies (summed in atom order), dE/dB.
    p.e[0] = 0.0;
    for (int i0 = a0; i0 < a1; i0 += 8) {
        const int cnt = min(8, n - i0);
        const __mmask8 m = (__mmask8) ((1u << cnt) - 1);
        auto load = [&](const vector<double>& v) { return _mm512_maskz_loadu_pd(m, v.data() + i0); };
        const __m512d orr = load(s.offsetRadius), radius = orr + s.offset, psi = _mm512_load_pd(&I[i0]) * orr;
        const __m512d alpha = load(s.alpha), beta = load(s.beta), gamma = load(s.gamma), q = load(s.charge);
        const __m512d th = tanh_pd(alpha * psi - beta * psi * psi + gamma * psi * psi * psi);
        const __m512d Bi = 1.0 / (1.0 / orr - th / radius);
        _mm512_mask_storeu_pd(&B[i0], m, Bi);
        _mm512_mask_storeu_pd(&Bpad[i0], m, Bi);
        const __m512d invBi = 1.0 / Bi;
        _mm256_mask_storeu_ps(&Bf[i0], m, _mm512_cvtpd_ps(Bi));
        _mm256_mask_storeu_ps(&invBf[i0], m, _mm512_cvtpd_ps(invBi));
        _mm256_mask_storeu_ps(&invBfM4L2[i0], m, _mm512_cvtpd_ps(invBi * (-0.25 * 1.4426950408889634074)));
        _mm512_mask_storeu_pd(&dBdI[i0], m, Bi * Bi * (1.0 - th * th) * (alpha - 2.0 * beta * psi + 3.0 * gamma * psi * psi)
                                                * orr / radius);
        const __m512d q2 = q * q;
        __m512d ek = _mm512_set1_pd(1.0);
        if (s.kappa > 0)
            for (int l = 0; l < cnt; l++)
                ek[l] = exp(-s.kappa * Bi[l]);
        const __m512d g = st.epsIn - ek * st.epsOutInv;
        const __m512d eg = -0.5 * s.gbConstant * g * q2 / Bi;
        __m512d d = -0.5 * s.gbConstant * q2 * (s.kappa * ek * st.epsOutInv / Bi - g / (Bi * Bi)), esa = eg;
        if (s.useSA) {
            const __m512d rb = radius / Bi, rb2 = rb * rb, rb6 = rb2 * rb2 * rb2;
            esa = s.saFactor * (radius + s.probeRadius) * (radius + s.probeRadius) * rb6;
            d += -6.0 * esa / Bi;
        }
        _mm512_mask_storeu_pd(&dEdB[i0], m, d);
        if (includeEnergy)
            for (int l = 0; l < cnt; l++) {
                p.e[0] += eg[l];
                if (s.useSA)
                    p.e[0] += esa[l];
            }
    }
    for (AVec<double>* v : {&p.fx, &p.fy, &p.fz})
        fill(v->begin(), v->end(), 0.0);
    if (t)
        fill(p.dEdB.begin(), p.dEdB.end(), 0.0);
    mt::barrier(nt);
    const bool salt = s.kappa > 0;
    for (const Part::Seg& g : p.seg[1]) {
        const Tile *t0 = parts[g.q].tiles.data() + g.k0, *t1 = parts[g.q].tiles.data() + g.k1;
        float* c = &parts[g.q].cache[g.k0 * CL * CL];
        const uint16_t* m = &parts[g.q].masks[g.k0 * 3 * CL];
        const uint8_t* b = &parts[g.q].blocks[g.k0];
        if (hasNB) {
            if (salt)
                pairPass<PER, CUT, true, true>(p, t0, t1, c, m, b);
            else if constexpr (!NECK)
                pairPassOBC<PER, CUT, true>(p, t0, t1, c, m, b);
            else
                pairPass<PER, CUT, true, false>(p, t0, t1, c, m, b);
        }
        else {
            if (salt)
                pairPass<PER, CUT, false, true>(p, t0, t1, c, m, b);
            else if constexpr (!NECK)
                pairPassOBC<PER, CUT, false>(p, t0, t1, c, m, b);
            else
                pairPass<PER, CUT, false, false>(p, t0, t1, c, m, b);
        }
    }
    alignas(64) double esum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (includeEnergy)
        for (const Part::Seg& g : p.seg[1]) {
            const Tile *t0 = parts[g.q].tiles.data() + g.k0, *t1 = parts[g.q].tiles.data() + g.k1;
            const uint8_t* b = &parts[g.q].blocks[g.k0];
            if (hasNB)
                energyPass<PER, CUT, true>(t0, t1, b, esum);
            else
                energyPass<PER, CUT, false>(t0, t1, b, esum);
        }
    p.e[1] = _mm512_reduce_add_pd(_mm512_load_pd(esum));
    mt::barrier(nt);
    const uint64_t t3 = timed ? __rdtsc() : 0;
    if (includeForces) {
        for (int q = 1; q < nt; q++)
            for (int i = a0; i < a1; i++)
                dEdB[i] += parts[q].dEdB[i];
        for (int i = a0; i < a1; i++) {
            dEdId[i] = dEdB[i] * dBdI[i];
            dEdIf[i] = (float) dEdId[i];
        }
        mt::barrier(nt);
        for (const Part::Seg& g : p.seg[1]) {
            Part& o = parts[g.q];
            const Tile *ta = o.tiles.data() + g.k0, *tb = o.tiles.data() + g.k1;
            bornPass<PER, CUT, NECK, true>(p, ta, tb, nullptr, &o.cache[g.k0 * CL * CL],
                                           &o.masks[g.k0 * 3 * CL], &o.blocks[g.k0]);
        }
        if (exclLoop)
            exactBatch<PER, CUT, NECK, OBC, true, true>(p, p.exI.data(), p.exJ.data(), (int) p.exI.size(), includeForces);
        exactBatch<PER, CUT, NECK, OBC, true, false>(p, p.qI.data(), p.qJ.data(), p.qn, includeForces);
    }
    p.e[2] = hasNB ? exceptionsAndDispersion(p, includeForces, t == nt - 1) : 0.0;
    if (includeForces) {
        mt::barrier(nt);
        for (int q = 1; q < nt; q++)
            for (int i = a0; i < a1; i++) {
                fx[i] += parts[q].fx[i];
                fy[i] += parts[q].fy[i];
                fz[i] += parts[q].fz[i];
            }
        for (int i = a0; i < a1; i++)
            forces[i] += Vec3(fx[i], fy[i], fz[i]);
    }
    if (prof) {
        p.runTsc += __rdtsc() - run0;
        p.waitTsc += mt::takeWaitTsc();
    }
    if (timed) {
        const uint64_t t4 = __rdtsc();
        cyc[0] += t1 - tscStart;
        cyc[1] += t2 - t1;
        cyc[2] += t3 - t2;
        cyc[3] += t4 - t3;
    }
}

// Thread t's share of the passes (L = 0: pass A, 1: passes B and C): all threads' tiles in order, cut into nt
// contiguous ranges of equal cost. Thread s lists its tiles (L = 0) or its pass-A share (L = 1), of cost sum[L].
// Ranges start only at a ci run start + a multiple of HOLD tiles, so each ci's float i-side sums (RowSums) group as in
// one thread: results equal 1 thread's up to the order of the double reductions.
void Avx512GBEngine::share(int t, int L) {
    if (nt == 1) {
        parts[0].seg[L].assign(1, {0, 0, (int) parts[0].tiles.size()});
        return;
    }
    uint64_t total = 0;
    for (const Part& s : parts)
        total += s.sum[L];
    auto cut = [&](uint64_t x) {  // the first allowed start with a cost of >= x before it, as (thread q, its tile k)
        uint64_t before = 0;
        int s = 0;
        while (s < nt && before + parts[s].sum[L] <= x)
            before += parts[s++].sum[L];
        if (s == nt)
            return make_pair(nt, 0);
        const Part::Seg all = {s, 0, (int) parts[s].tiles.size()};
        const Part::Seg *g0 = L ? parts[s].seg[0].data() : &all, *g1 = L ? g0 + parts[s].seg[0].size() : g0 + 1;
        for (const Part::Seg* g = g0; g != g1; g++) {  // a segment starts at an allowed cut
            const vector<Tile>& tl = parts[g->q].tiles;
            for (int k = g->k0, run = k; k < g->k1; before += parts[g->q].rows[L][k++]) {
                if (k > g->k0 && tl[k].ci != tl[k - 1].ci)
                    run = k;
                if (before >= x && (k - run) % HOLD == 0)
                    return make_pair(g->q, k);
            }
        }
        return make_pair(g1[-1].q, g1[-1].k1);
    };
    const pair<int, int> lo = cut(total * t / nt), hi = cut(total * (t + 1) / nt);
    vector<Part::Seg>& seg = parts[t].seg[L];
    seg.clear();
    for (int q = lo.first; q < nt && q <= hi.first; q++) {
        const int k0 = q == lo.first ? lo.second : 0, k1 = q == hi.first ? hi.second : (int) parts[q].tiles.size();
        if (k0 < k1)
            seg.push_back({q, k0, k1});
    }
}

// Thread t's tile rows in the next evaluation: equal shares of this build's time, taken as uniform over each thread's
// rows. The tile list, and so every result, is the same for any split.
void Avx512GBEngine::rebalance(int t) {
    uint64_t total = 0;
    for (const Part& s : parts)
        total += s.ci1 > s.ci0 ? s.buildCyc : 0;
    auto row = [&](int k) {  // the row where the build time (of threads with rows) reaches k / nt of the total
        double x = (double) total * k / nt;
        for (const Part& s : parts)
            if (s.ci1 > s.ci0) {
                if (x < s.buildCyc)
                    return s.ci0 + (int) lround(x / s.buildCyc * (s.ci1 - s.ci0));
                x -= s.buildCyc;
            }
        return st.nc;
    };
    parts[t].nextCi[0] = row(t);
    parts[t].nextCi[1] = row(t + 1);
}

double Avx512GBEngine::compute(const vector<Vec3>& pos, const Vec3* box, vector<Vec3>& forces, bool includeForces,
                               bool includeEnergy) {
    if (st.periodic) {
        // Pairs at half a box are in range only if an edge is below 2 rc or within its cutoff band. Their image
        // direction, and GBSAOBCForce's per-direction chain term, follow Reference's floor(d/L + 0.5), which float
        // coordinates cannot reproduce: evaluate such boxes exactly.
        const double h = 0.5 * min(box[0][0], min(box[1][1], box[2][2]));
        if (h * h <= st.s.cutoff * st.s.cutoff * (1.0 + 2e-5)) {
            if (!halfBox)
                halfBox = makeReferenceEngine(st.s);
            return halfBox->compute(pos, box, forces, includeForces, includeEnergy);
        }
    }
    tscStart = prof ? __rdtsc() : 0;
    if (prof && calls == 0) {
        tsc0 = tscStart;
        wall0 = std::chrono::steady_clock::now();
    }
    sp.setup(st, pos, box);
    auto run = [&](auto neck, auto obc) {  // model: GBneck2 family (neck), obc2.xml (neither), GBSAOBCForce (obc)
        constexpr bool NECK = decltype(neck)::value, OBC = decltype(obc)::value;
        auto body = [&](int t) {
            if (st.periodic)
                runPasses<true, true, NECK, OBC>(t, forces, includeForces, includeEnergy);
            else if (st.cutoff)
                runPasses<false, true, NECK, OBC>(t, forces, includeForces, includeEnergy);
            else
                runPasses<false, false, NECK, OBC>(t, forces, includeForces, includeEnergy);
        };
        mt::run(nt, body);
    };
    if (st.s.neck)
        run(true_type(), false_type());
    else if (st.s.obc)
        run(false_type(), true_type());
    else
        run(false_type(), false_type());
    double energy = 0.0;  // in thread order: per-atom terms, pair terms, exceptions
    for (int k = 0; k < 3; k++)
        for (const Part& p : parts)
            energy += p.e[k];
    if (prof) {
        calls++;
        for (const Part& p : parts) {
            tilesSum += p.tiles.size();
            pairsSum += p.pairs;
            for (size_t k = 0; k < p.tiles.size(); k++) {
                blocksSum[0] += __builtin_popcount(p.blocks[k] & 0xF);
                blocksSum[1] += __builtin_popcount(p.blocks[k] >> 4);
            }
        }
    }
    return includeEnergy ? energy : 0.0;
}

Avx512GBEngine::~Avx512GBEngine() {
    if (!prof || !calls)
        return;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    const double ghz = secs > 0 ? (double) (__rdtsc() - tsc0) / secs / 1e9 : 0.0;
    uint64_t nVec = 0, nSlow = 0, nNeck = 0;  // pass A
    for (const Part& p : parts) {
        nVec += p.nVec[0];
        nSlow += p.nSlow[0];
        nNeck += p.nNeck[0];
    }
    std::string waits;  // per thread: share of its runPasses time spent in barriers
    for (const Part& p : parts)
        waits += (waits.empty() ? "" : ", ") + std::to_string(p.runTsc ? (double) p.waitTsc / p.runTsc : 0.0).substr(0, 5);
    const char* path = getenv("FASTGB_PROFILE_FILE");
    FILE* f = path ? fopen(path, "a") : stderr;
    if (!f)
        return;
    fprintf(f, "%s{\"engine\": \"avx512\", \"calls\": %llu, \"atoms\": %d, \"tiles\": %.1f, \"pair_slots\": %.1f, "
            "\"marked_B\": %.1f, \"marked_C\": %.1f, "
            "\"tsc_ghz\": %.4f, \"tsc\": {\"tile\": %.0f, \"A\": %.0f, \"atom_B\": %.0f, \"C\": %.0f}, "
            "\"vectors\": %.1f, \"slow_frac\": %.4f, \"neck_frac\": %.4f, \"wait_frac\": [%s]}\n",
            path ? "" : "FASTGB_PROFILE ", (unsigned long long) calls, st.n, (double) tilesSum / calls,
            (double) pairsSum / calls, (double) blocksSum[0] / calls, (double) blocksSum[1] / calls, ghz,
            (double) cyc[0] / calls, (double) cyc[1] / calls, (double) cyc[2] / calls, (double) cyc[3] / calls,
            (double) nVec / calls, nVec ? (double) nSlow / nVec : 0.0, nVec ? (double) nNeck / nVec : 0.0, waits.c_str());
    if (path)
        fclose(f);
}

std::unique_ptr<GBEngine> FastGB::makeAvx512Engine(const GBSetup& setup) {
    return std::unique_ptr<GBEngine>(new Avx512GBEngine(setup));
}
