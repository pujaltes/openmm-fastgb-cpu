#ifndef FASTGB_AVX512MATH_H_
#define FASTGB_AVX512MATH_H_

// SIMD maths (float ~1-2 ulp; double log ~1e-16) and pair geometry of the AVX-512 engine. Include only from sources
// compiled with the AVX-512 flags.
#include "FastCommon.h"
#include <cpuid.h>
#include <cstring>
#include <immintrin.h>

#define FASTGB_COLD __attribute__((noinline, cold))

namespace FastGB {
// Internal linkage, as when everything was one source file: out-of-line helpers (transposeSum16, the cold paths) stay
// local, so GCC keeps its IPA register allocation around their calls in the hot loops.
namespace {

inline __m512 set1(float x) { return _mm512_set1_ps(x); }

// Runtime CPU microarchitecture detection: Ice Lake server (0x6A/0x6C) vs SPR/EMR/default.
// FASTGB_CPU=icx|spr overrides for A/B timing and cross-variant testing on any AVX-512 host.
// Cached once per process (per translation unit) so hot per-step calls never run getenv()/cpuid.
inline bool isIcxCpu() {
    static const bool cached = []() {
        if (const char* env = std::getenv("FASTGB_CPU")) {
            if (std::strcmp(env, "icx") == 0) return true;
            if (std::strcmp(env, "spr") == 0) return false;
        }
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx))
            return false;
        const unsigned family = ((eax >> 8) & 0xF) + ((eax >> 20) & 0xFF);
        const unsigned model = ((eax >> 4) & 0xF) | (((eax >> 16) & 0xF) << 4);
        return family == 6 && (model == 0x6A || model == 0x6C);
    }();
    return cached;
}

// The pair loops take ROWS rows (i atoms) per step and interleave their statement blocks: a row's maths is one long
// dependency chain, and ROWS independent chains keep the out-of-order core busy (4 measured best of 2, 4, 8).
constexpr int ROWS = 4;
static_assert(CL % ROWS == 0, "row blocks have no tail");

inline __m512 rsqrt_nr(__m512 x) {  // 1/sqrt(x): rsqrt14 + one Newton step with FMA residual
    const __m512 y = _mm512_rsqrt14_ps(x);
    const __m512 e = _mm512_fnmadd_ps(_mm512_mul_ps(x, y), y, set1(1.0f));
    return _mm512_fmadd_ps(_mm512_mul_ps(y, set1(0.5f)), e, y);
}

inline __m512 rcp_nr(__m512 x) {  // 1/x: rcp14 + one Newton step
    const __m512 y = _mm512_rcp14_ps(x);
    const __m512 e = _mm512_fnmadd_ps(x, y, set1(1.0f));
    return _mm512_fmadd_ps(y, e, y);
}

inline __m512 exp_ps(__m512 x) {  // e^x for x >= -87 (callers clamp: no denormals), Cephes-style, ~1 ulp
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, set1(1.44269504088896341f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, set1(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, set1(-2.12194440e-4f), r);
    __m512 p = set1(1.9875691500E-4f);
    p = _mm512_fmadd_ps(p, r, set1(1.3981999507E-3f));
    p = _mm512_fmadd_ps(p, r, set1(8.3334519073E-3f));
    p = _mm512_fmadd_ps(p, r, set1(4.1665795894E-2f));
    p = _mm512_fmadd_ps(p, r, set1(1.6666665459E-1f));
    p = _mm512_fmadd_ps(p, r, set1(5.0000001201E-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, set1(1.0f)));
    return _mm512_scalef_ps(p, n);
}

// 2^x for x >= -125.5 (clamped by caller: no denormals); exact integer split f = x - round(x) in [-0.5, 0.5],
// degree-5 relative minimax polynomial (max exact rel err 7.68e-8, float32 Horner 2.0e-7).
inline __m512 exp2_ps(__m512 x) {
    const __m512 n = _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(x, n);
    __m512 p = set1(1.326697064e-03f);
    p = _mm512_fmadd_ps(p, f, set1(9.675459936e-03f));
    p = _mm512_fmadd_ps(p, f, set1(5.550742522e-02f));
    p = _mm512_fmadd_ps(p, f, set1(2.402212173e-01f));
    p = _mm512_fmadd_ps(p, f, set1(6.931469440e-01f));
    p = _mm512_fmadd_ps(p, f, set1(1.000000119e+00f));
    return _mm512_scalef_ps(p, n);
}

inline __m512 poly8(const float* c, __m512 u) {
    __m512 p = set1(c[8]);
    for (int k = 7; k >= 0; k--)
        p = _mm512_fmadd_ps(p, u, set1(c[k]));
    return p;
}

inline __m512 poly4(const float* c, __m512 u) {
    __m512 p = set1(c[4]);
    for (int k = 3; k >= 0; k--)
        p = _mm512_fmadd_ps(p, u, set1(c[k]));
    return p;
}

inline __m512 poly3(const float* c, __m512 u) {
    __m512 p = set1(c[3]);
    p = _mm512_fmadd_ps(p, u, set1(c[2]));
    p = _mm512_fmadd_ps(p, u, set1(c[1]));
    return _mm512_fmadd_ps(p, u, set1(c[0]));
}

inline __m512 poly2(const float* c, __m512 u) {
    __m512 p = _mm512_fmadd_ps(set1(c[2]), u, set1(c[1]));
    return _mm512_fmadd_ps(p, u, set1(c[0]));
}

inline __m512d rcp_pd(__m512d x) {  // 1/x in double: rcp14 + two Newton steps (~1 ulp), no vdivpd
    const __m512d one = _mm512_set1_pd(1.0);
    __m512d y = _mm512_rcp14_pd(x);
    y = _mm512_fmadd_pd(y, _mm512_fnmadd_pd(x, y, one), y);
    return _mm512_fmadd_pd(y, _mm512_fnmadd_pd(x, y, one), y);
}

inline __m512d log_pd(__m512d x) {  // natural log, x > 0 normal
    __m512d m = _mm512_getmant_pd(x, _MM_MANT_NORM_p75_1p5, _MM_MANT_SIGN_src);  // [0.75, 1.5)
    __m512d e = _mm512_getexp_pd(x);
    e = _mm512_mask_add_pd(e, _mm512_cmp_pd_mask(m, _mm512_set1_pd(1.0), _CMP_LT_OQ), e, _mm512_set1_pd(1.0));
    const __m512d z = _mm512_mul_pd(_mm512_sub_pd(m, _mm512_set1_pd(1.0)), rcp_pd(_mm512_add_pd(m, _mm512_set1_pd(1.0))));
    const __m512d z2 = _mm512_mul_pd(z, z);
    __m512d p = _mm512_set1_pd(1.0 / 23);  // 2 atanh(z) = 2 sum z^(2k+1)/(2k+1), |z| <= 0.2: k <= 11 -> 1e-17
    for (int k = 10; k >= 0; k--)
        p = _mm512_fmadd_pd(p, z2, _mm512_set1_pd(1.0 / (2 * k + 1)));
    const __m512d lm = _mm512_mul_pd(_mm512_mul_pd(z, p), _mm512_set1_pd(2.0));
    return _mm512_fmadd_pd(e, _mm512_set1_pd(0.69314718055994530942), lm);
}

// Closed-form Ivdw(r; or1, s2) and d/dr in double with Lepton's branch conventions (vector version of
// ExactGeometry::ivdw); lanes with r + s2 - or1 < 0 give 0. OBC: GBSAOBCForce's Reference semantics (ReferenceObc):
// on if or1 < r + s2, plus the engulfed term 1/or1 - 1/L if or1 < s2 - r, and dT = -t3 (L, U held fixed, no
// derivative of the engulfed term). N independent sets of lanes; each statement block runs over all N, so their long
// dependency chains (reciprocals, log) overlap.
template <bool OBC, int N>
inline void ivdw_pd(const __m512d* r, const __m512d* or1, const __m512d* s2, __m512d* T, __m512d* dT) {
    const __m512d one = _mm512_set1_pd(1.0), zero = _mm512_setzero_pd();
    const __m512d half = _mm512_set1_pd(0.5), quarter = _mm512_set1_pd(0.25);
    __mmask8 on[N];
    __m512d dL[N], Ls[N], iL[N], iU[N], ir[N], lg[N];
    for (int n = 0; n < N; n++) {
        on[n] = OBC ? _mm512_cmp_pd_mask(_mm512_add_pd(r[n], s2[n]), or1[n], _CMP_GT_OQ)
                    : _mm512_cmp_pd_mask(_mm512_sub_pd(_mm512_add_pd(r[n], s2[n]), or1[n]), zero, _CMP_GE_OQ);
        const __m512d U = _mm512_add_pd(r[n], s2[n]), rs = _mm512_sub_pd(r[n], s2[n]);
        const __m512d D = _mm512_abs_pd(rs);
        const __mmask8 orGeD = _mm512_cmp_pd_mask(_mm512_sub_pd(or1[n], D), zero, _CMP_GE_OQ);
        const __m512d L = _mm512_mask_blend_pd(orGeD, D, or1[n]);  // max(or1, D) with step(or1-D) tie-break
        const __m512d dD = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(rs, zero, _CMP_GE_OQ), _mm512_set1_pd(-1.0), one);
        dL[n] = _mm512_maskz_mov_pd(~orGeD, dD);
        const __m512d Us = _mm512_mask_blend_pd(on[n], one, U);  // keep the dead lanes finite
        Ls[n] = _mm512_mask_blend_pd(on[n], one, L);
        iL[n] = rcp_pd(Ls[n]);
        iU[n] = rcp_pd(Us);
        ir[n] = rcp_pd(r[n]);
    }
    for (int n = 0; n < N; n++)
        lg[n] = log_pd(_mm512_mul_pd(Ls[n], iU[n]));
    for (int n = 0; n < N; n++) {
        const __m512d a = _mm512_sub_pd(r[n], _mm512_mul_pd(_mm512_mul_pd(s2[n], s2[n]), ir[n]));
        // 1/U^2 - 1/L^2: one rounding (b), but two in the GBneck-family dT, as GCC contracted them when T and dT were
        // computed in separate passes
        const __m512d iU2 = _mm512_mul_pd(iU[n], iU[n]), iL2 = _mm512_mul_pd(iL[n], iL[n]);
        const __m512d b = _mm512_fnmadd_pd(iL[n], iL[n], iU2);
        __m512d t = _mm512_add_pd(_mm512_sub_pd(iL[n], iU[n]), _mm512_mul_pd(quarter, _mm512_mul_pd(a, b)));
        t = _mm512_add_pd(t, _mm512_mul_pd(half, _mm512_mul_pd(lg[n], ir[n])));
        if (OBC) {
            const __mmask8 engulfed = _mm512_mask_cmp_pd_mask(on[n], or1[n], _mm512_sub_pd(s2[n], r[n]), _CMP_LT_OQ);
            t = _mm512_mask_add_pd(t, engulfed, t, _mm512_mul_pd(_mm512_set1_pd(2.0), _mm512_sub_pd(rcp_pd(or1[n]), iL[n])));
        }
        T[n] = _mm512_maskz_mul_pd(on[n], half, t);
        const __m512d da = _mm512_add_pd(one, _mm512_mul_pd(_mm512_mul_pd(s2[n], s2[n]), _mm512_mul_pd(ir[n], ir[n])));
        if (OBC) {  // -t3 = da (1/U^2 - 1/L^2) / 8 - log(L/U) / (4 r^2)
            dT[n] = _mm512_maskz_sub_pd(on[n], _mm512_mul_pd(_mm512_set1_pd(0.125), _mm512_mul_pd(da, b)),
                                        _mm512_mul_pd(quarter, _mm512_mul_pd(lg[n], _mm512_mul_pd(ir[n], ir[n]))));
            continue;
        }
        const __m512d iU3 = _mm512_mul_pd(iU2, iU[n]), iL3 = _mm512_mul_pd(iL2, iL[n]);
        const __m512d db = _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(-2.0), iU3),
                                         _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(2.0), iL3), dL[n]));
        const __m512d b2 = _mm512_sub_pd(iU2, iL2);
        __m512d d = _mm512_add_pd(_mm512_sub_pd(iU2, _mm512_mul_pd(dL[n], iL2)),
                                  _mm512_mul_pd(quarter, _mm512_add_pd(_mm512_mul_pd(da, b2), _mm512_mul_pd(a, db))));
        const __m512d inner = _mm512_sub_pd(_mm512_mul_pd(_mm512_sub_pd(_mm512_mul_pd(dL[n], iL[n]), iU[n]), ir[n]),
                                            _mm512_mul_pd(lg[n], _mm512_mul_pd(ir[n], ir[n])));
        d = _mm512_add_pd(d, _mm512_mul_pd(half, inner));
        dT[n] = _mm512_maskz_mul_pd(on[n], half, d);
    }
}

// d -= L floor(d/L + 0.5) per component, with ReferenceForce's image choice (d/L correctly rounded, then + 0.5) but no
// vdivpd: t = d (1/L) + 0.5 rounded once is within 2^-51 (|t| + 1) of Reference's fl(fl(d/L) + 0.5), so their floors
// agree unless t lies within 2^-45 (|t| + 1) of an integer (ties at L/2 among them); a batch with such a lane divides.
inline void minimumImage(__m512d d[3], const __m512d L[3], const __m512d iL[3]) {
    const int R = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;
    const __m512d half = _mm512_set1_pd(0.5), eps = _mm512_set1_pd(0x1p-45);
    __m512d k[3];
    __mmask8 near = 0;
    for (int c = 0; c < 3; c++) {
        const __m512d t = _mm512_fmadd_pd(d[c], iL[c], half);
        const __m512d frac = _mm512_reduce_pd(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);  // t - round(t)
        near |= _mm512_cmp_pd_mask(_mm512_abs_pd(frac), _mm512_fmadd_pd(_mm512_abs_pd(t), eps, eps), _CMP_LE_OQ);
        k[c] = _mm512_roundscale_pd(t, R);
    }
    if (near)
        for (int c = 0; c < 3; c++)
            k[c] = _mm512_roundscale_pd(_mm512_add_pd(_mm512_div_pd(d[c], L[c]), half), R);
    for (int c = 0; c < 3; c++)
        d[c] = _mm512_fnmadd_pd(L[c], k[c], d[c]);
}

// tanh(u) bit for bit as glibc's (fdlibm s_tanh.c with s_expm1.c, every operation rounded on its own: no FMA).
inline __m512d tanh_pd(__m512d u) {
    const int R = _MM_FROUND_CUR_DIRECTION;  // the _round forms are builtins GCC never contracts into an FMA
    auto add = [](__m512d a, __m512d b) { return _mm512_add_round_pd(a, b, R); };
    auto sub = [](__m512d a, __m512d b) { return _mm512_sub_round_pd(a, b, R); };
    auto mul = [](__m512d a, __m512d b) { return _mm512_mul_round_pd(a, b, R); };
    auto div = [](__m512d a, __m512d b) { return _mm512_div_round_pd(a, b, R); };
    auto c = [](double v) { return _mm512_set1_pd(v); };
    auto bits = [](long long b) { return _mm512_castsi512_pd(_mm512_set1_epi64(b)); };
    const __m512d au = _mm512_abs_pd(u), one = c(1.0), two = c(2.0), sign = _mm512_and_pd(u, c(-0.0));
    const __mmask8 ge1 = _mm512_cmp_pd_mask(au, one, _CMP_GE_OQ);
    // t = expm1(x) for x = 2|u| (|u| >= 1: 2 <= x < 44, k = 3..63) or x = -2|u| (|u| < 1: k = 0..-3)
    const __m512d x0 = mul(_mm512_mask_blend_pd(ge1, c(-2.0), two), au);
    const __m512d ax = _mm512_abs_pd(x0);
    const __mmask8 reduce = _mm512_cmp_pd_mask(ax, bits(0x3fd62e4300000000), _CMP_GE_OQ);     // |x| > 0.5 ln2
    const __mmask8 m1 = reduce & _mm512_cmp_pd_mask(ax, bits(0x3ff0a2b200000000), _CMP_LT_OQ);  // and < 1.5 ln2: k = -1
    __m512d k = _mm512_roundscale_pd(add(mul(c(1.44269504088896338700e+00), x0), _mm512_mask_blend_pd(ge1, c(-0.5), c(0.5))),
                                     _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    k = _mm512_maskz_mov_pd(reduce, _mm512_mask_blend_pd(m1, k, c(-1.0)));
    const __m512d hi = sub(x0, mul(k, c(6.93147180369123816490e-01))), lo = mul(k, c(1.90821492927058770002e-10));
    const __m512d x = sub(hi, lo), cr = sub(sub(hi, x), lo);  // k = 0: x = x0
    const __m512d hfx = mul(c(0.5), x), hxs = mul(x, hfx);
    const __m512d R1 = add(one, mul(hxs, c(-3.33333333333331316428e-02))), h2 = mul(hxs, hxs);
    const __m512d R2 = add(c(1.58730158725481460165e-03), mul(hxs, c(-7.93650757867487942473e-05))), h4 = mul(h2, h2);
    const __m512d R3 = add(c(4.00821782732936239552e-06), mul(hxs, c(-2.01099218183624371326e-07)));
    const __m512d r1 = add(add(R1, mul(h2, R2)), mul(h4, R3));
    const __m512d t = sub(c(3.0), mul(r1, hfx));
    const __m512d e = mul(hxs, div(sub(r1, t), sub(c(6.0), mul(x, t))));
    const __m512d ek = sub(sub(mul(x, sub(e, cr)), cr), hxs);
    __m512d em1 = sub(x, sub(mul(x, e), hxs));                                                       // k = 0
    em1 = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(k, c(-1.0), _CMP_EQ_OQ), em1,
                               sub(mul(c(0.5), sub(x, ek)), c(0.5)));                                // k = -1
    em1 = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(k, c(-2.0), _CMP_LE_OQ) | _mm512_cmp_pd_mask(k, c(56.0), _CMP_GT_OQ),
                               em1, sub(_mm512_scalef_pd(sub(one, sub(ek, x)), k), one));            // k <= -2, > 56
    const __m512d p = _mm512_scalef_pd(one, -k);                                                    // 2^-k
    em1 = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(k, c(2.0), _CMP_GE_OQ) & _mm512_cmp_pd_mask(k, c(20.0), _CMP_LT_OQ),
                               em1, _mm512_scalef_pd(sub(sub(one, p), sub(ek, x)), k));              // 2 <= k < 20
    em1 = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(k, c(20.0), _CMP_GE_OQ) & _mm512_cmp_pd_mask(k, c(56.0), _CMP_LE_OQ),
                               em1, _mm512_scalef_pd(add(sub(x, add(ek, p)), one), k));              // 20 <= k <= 56
    // |u| >= 1: 1 - 2/(t + 2), else -t/(t + 2); then u's sign
    const __m512d q = div(_mm512_mask_blend_pd(ge1, _mm512_xor_pd(em1, c(-0.0)), two), add(em1, two));
    const __m512d z = _mm512_xor_pd(_mm512_mask_blend_pd(ge1, q, sub(one, q)), sign);
    // |u| >= 22 (and +-inf): +-1; |u| < 2^-55 (and +-0): u (1 + u)
    const __m512d big = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(au, c(22.0), _CMP_GE_OQ), z, _mm512_xor_pd(one, sign));
    return _mm512_mask_blend_pd(_mm512_cmp_pd_mask(au, bits(0x3c80000000000000), _CMP_LT_OQ), big, mul(u, add(one, u)));
}

inline __m512d exp_pd(__m512d x) {  // e^x in double for x >= -700, ~1 ulp (Cody-Waite + degree-13 Taylor)
    const __m512d n = _mm512_roundscale_pd(_mm512_mul_pd(x, _mm512_set1_pd(1.4426950408889634)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(n, _mm512_set1_pd(6.93147180369123816490e-01), x);
    r = _mm512_fnmadd_pd(n, _mm512_set1_pd(1.90821492927058770002e-10), r);
    double c = 1.0;
    for (int k = 2; k <= 13; k++)
        c /= k;
    __m512d p = _mm512_set1_pd(c);  // 1/13!
    for (int k = 12; k >= 0; k--) {
        double ck = 1.0;
        for (int m = 2; m <= k; m++)
            ck /= m;
        p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(ck));
    }
    return _mm512_scalef_pd(p, n);
}

// The 3 doubles at base + S idx[l] in lane l of x, y, z: 8 loads and 11 shuffles instead of three vgatherdpd (22 cycles
// each on Ice Lake).
template <int S>
inline void load3x8(const double* base, const int32_t* idx, __m512d& x, __m512d& y, __m512d& z) {
    __m512d r[4];  // rows j | j + 2, j = 0, 1, 4, 5
    for (int k = 0; k < 4; k++) {
        const int j = k / 2 * 4 + k % 2;
        r[k] = _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_maskz_loadu_pd(7, base + S * idx[j])),
                                  _mm256_maskz_loadu_pd(7, base + S * idx[j + 2]), 1);
    }
    const __m512d l01 = _mm512_unpacklo_pd(r[0], r[1]), l45 = _mm512_unpacklo_pd(r[2], r[3]);  // x x | z z | x x | z z
    x = _mm512_shuffle_f64x2(l01, l45, 0x88);
    y = _mm512_shuffle_f64x2(_mm512_unpackhi_pd(r[0], r[1]), _mm512_unpackhi_pd(r[2], r[3]), 0x88);
    z = _mm512_shuffle_f64x2(l01, l45, 0xdd);
}

inline __m512d gather8(const double* base, const int32_t* idx) {  // loads and inserts: 7 cycles vs 22 (Ice Lake)
    return _mm512_setr_pd(base[idx[0]], base[idx[1]], base[idx[2]], base[idx[3]], base[idx[4]], base[idx[5]],
                          base[idx[6]], base[idx[7]]);
}

inline void addToDouble(double* dst, __m512 v) {  // dst[0..15] += v
    _mm512_storeu_pd(dst, _mm512_add_pd(_mm512_loadu_pd(dst), _mm512_cvtps_pd(_mm512_castps512_ps256(v))));
    _mm512_storeu_pd(dst + 8, _mm512_add_pd(_mm512_loadu_pd(dst + 8),
                                            _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1)))));
}

// 16 vectors v[k] -> one vector whose lane k is sum_l v[k][l] (46 shuffles/adds instead of 16 reductions).
inline __m512 transposeSum16(const __m512* v) {
    __m512 a[8], b[4];
    for (int m = 0; m < 8; m++) {
        const __m512 x = v[2 * m], y = v[2 * m + 1];
        a[m] = _mm512_add_ps(_mm512_shuffle_f32x4(x, y, _MM_SHUFFLE(1, 0, 1, 0)),
                             _mm512_shuffle_f32x4(x, y, _MM_SHUFFLE(3, 2, 3, 2)));
    }
    for (int p = 0; p < 4; p++) {
        const __m512 x = a[2 * p], y = a[2 * p + 1];
        b[p] = _mm512_add_ps(_mm512_shuffle_f32x4(x, y, _MM_SHUFFLE(2, 0, 2, 0)),
                             _mm512_shuffle_f32x4(x, y, _MM_SHUFFLE(3, 1, 3, 1)));
    }
    const __m512 s = _mm512_add_ps(_mm512_unpacklo_ps(b[0], b[1]), _mm512_unpackhi_ps(b[0], b[1]));
    const __m512 t = _mm512_add_ps(_mm512_unpacklo_ps(b[2], b[3]), _mm512_unpackhi_ps(b[2], b[3]));
    const __m512 r = _mm512_add_ps(_mm512_shuffle_ps(s, t, _MM_SHUFFLE(1, 0, 1, 0)), _mm512_shuffle_ps(s, t, _MM_SHUFFLE(3, 2, 3, 2)));
    // lane 4c+q holds atom c+4q
    const __m512i perm = _mm512_set_epi32(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
    return _mm512_permutexvar_ps(perm, r);
}

// i-side sums of N quantities: row k (atom ci*CL+k) accumulates its lanes over up to HOLD consecutive tiles of one ci,
// then one transpose-reduction per quantity adds them to the double arrays (instead of one per tile).
constexpr int HOLD = 8;
template <int N>
struct RowSums {
    alignas(64) __m512 s[N][CL];
    double* const* out;
    int ci = -1, held = 0;
    explicit RowSums(double* const* o) : out(o) {
        for (int n = 0; n < N; n++)
            for (int k = 0; k < CL; k++)
                s[n][k] = _mm512_setzero_ps();
    }
    void tile(int c) {  // before each tile's rows
        if (c != ci || held == HOLD)
            flush();
        ci = c;
        held++;
    }
    void flush() {  // and after the last tile
        if (!held)
            return;
        for (int n = 0; n < N; n++) {
            addToDouble(out[n] + ci * CL, transposeSum16(s[n]));
            for (int k = 0; k < CL; k++)
                s[n][k] = _mm512_setzero_ps();
        }
        held = 0;
    }
};

struct PassConsts {
    __m512 rc2, band, L0, L1, L2, iL0, iL1, iL2;
};

inline PassConsts passConsts(const FastStatic& st, const FastStep& sp) {
    PassConsts c;
    c.rc2 = set1(st.rc2);
    c.band = set1(st.bandR2);
    c.L0 = set1(sp.Lf[0]);
    c.L1 = set1(sp.Lf[1]);
    c.L2 = set1(sp.Lf[2]);
    c.iL0 = set1(sp.invLf[0]);
    c.iL1 = set1(sp.invLf[1]);
    c.iL2 = set1(sp.invLf[2]);
    return c;
}

// Pair geometry of broadcast atom i against the j lanes: d = r_j - r_i (minimum image if wrap), r^2, cutoff mask.
template <bool PER, bool CUT>
inline __mmask16 geometry(const PassConsts& c, bool wrap, __m512 xj, __m512 yj, __m512 zj, float xi, float yi, float zi,
                          __mmask16 m0, __m512& dx, __m512& dy, __m512& dz, __m512& r2, __mmask16& band) {
    dx = _mm512_sub_ps(xj, set1(xi));
    dy = _mm512_sub_ps(yj, set1(yi));
    dz = _mm512_sub_ps(zj, set1(zi));
    if (PER && wrap) {
        const int R = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
        dx = _mm512_fnmadd_ps(_mm512_roundscale_ps(_mm512_mul_ps(dx, c.iL0), R), c.L0, dx);
        dy = _mm512_fnmadd_ps(_mm512_roundscale_ps(_mm512_mul_ps(dy, c.iL1), R), c.L1, dy);
        dz = _mm512_fnmadd_ps(_mm512_roundscale_ps(_mm512_mul_ps(dz, c.iL2), R), c.L2, dz);
    }
    r2 = _mm512_fmadd_ps(dx, dx, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dz, dz)));
    if (!CUT) {
        band = 0;
        return m0;
    }
    band = _mm512_mask_cmp_ps_mask(m0, _mm512_abs_ps(_mm512_sub_ps(r2, c.rc2)), c.band, _CMP_LE_OQ);
    return _mm512_mask_cmp_ps_mask(m0, r2, c.rc2, _CMP_LT_OQ);
}

FASTGB_COLD inline __mmask16 fixCutoff(const FastStatic& st, const FastStep& sp, __mmask16 m, __mmask16 band, int i,
                                       int cj) {
    for (unsigned b = band; b; b &= b - 1) {
        const int l = __builtin_ctz(b), j = cj * CL + l;
        if (sp.exact.r(i, j) < st.gbRc)
            m |= (__mmask16) (1u << l);
        else
            m &= (__mmask16) ~(1u << l);
    }
    return m;
}

// Band lanes: GB keeps r < rc (CustomGB; r <= rc for GBSAOBCForce), the NonbondedForce keeps r^2 <= rc^2 (Reference
// neighbour list).
FASTGB_COLD inline void fixCutoff2(const FastStatic& st, const FastStep& sp, __mmask16& m, __mmask16& mnb,
                                   __mmask16 band, int i, int cj) {
    const double rc2 = st.s.cutoff * st.s.cutoff;
    for (unsigned b = band; b; b &= b - 1) {
        const int l = __builtin_ctz(b), j = cj * CL + l;
        const __mmask16 bit = (__mmask16) (1u << l);
        m = sp.exact.r(i, j) < st.gbRc ? (__mmask16) (m | bit) : (__mmask16) (m & ~bit);
        mnb = sp.exact.r2(i, j) <= rc2 ? (__mmask16) (mnb | bit) : (__mmask16) (mnb & ~bit);
    }
}

} // namespace
} // namespace FastGB

#endif
