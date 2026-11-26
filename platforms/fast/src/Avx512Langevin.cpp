// AVX-512 parts of LangevinCore (see platforms/reference/src/LangevinCore.h): Gaussian random numbers and the star
// constraint solvers, 8 clusters with the same number of leaves per vector (same iteration as the per-cluster solver:
// Newton on the constraint equations with corrections along fixed bond vectors). Gaussian elimination needs no
// pivoting: the velocity matrix wc Gram(s) + diag(w_l |s_l|^2) is symmetric positive definite, and the position
// Jacobian (2 r_a.s_b in place of s_a.s_b, current bond vectors r ~ s) is a small perturbation of twice it.
#include "LangevinCore.h"
#include "Avx512Math.h"

using namespace FastGB;

namespace {

inline __m512i next(__m512i* s) {  // xoshiro256++, one stream per lane
    const __m512i result = _mm512_add_epi64(_mm512_rol_epi64(_mm512_add_epi64(s[0], s[3]), 23), s[0]);
    const __m512i t = _mm512_slli_epi64(s[1], 17);
    s[2] = _mm512_xor_si512(s[2], s[0]);
    s[3] = _mm512_xor_si512(s[3], s[1]);
    s[1] = _mm512_xor_si512(s[1], s[2]);
    s[0] = _mm512_xor_si512(s[0], s[3]);
    s[2] = _mm512_xor_si512(s[2], t);
    s[3] = _mm512_rol_epi64(s[3], 45);
    return result;
}

inline __m512d uniform(__m512i* s) {  // [-1, 1) in steps of 2^-53
    return _mm512_mul_pd(_mm512_cvtepi64_pd(_mm512_srai_epi64(next(s), 10)), _mm512_set1_pd(0x1.0p-53));
}

inline __m512d dot(const __m512d* a, const __m512d* b) {
    return _mm512_fmadd_pd(a[0], b[0], _mm512_fmadd_pd(a[1], b[1], _mm512_mul_pd(a[2], b[2])));
}

// Solves A x = b in place (b := x) lane by lane; false if a pivot is zero in any lane.
template <int K>
bool solve(__m512d (&A)[K][K], __m512d (&b)[K]) {
    __m512d inv[K];
    for (int c = 0; c < K; c++) {
        if (_mm512_cmp_pd_mask(A[c][c], _mm512_setzero_pd(), _CMP_EQ_OQ))
            return false;
        inv[c] = _mm512_div_pd(_mm512_set1_pd(1.0), A[c][c]);
        for (int r = c + 1; r < K; r++) {
            const __m512d f = _mm512_mul_pd(A[r][c], inv[c]);
            for (int j = c + 1; j < K; j++)
                A[r][j] = _mm512_fnmadd_pd(f, A[c][j], A[r][j]);
            b[r] = _mm512_fnmadd_pd(f, b[c], b[r]);
        }
    }
    for (int c = K - 1; c >= 0; c--) {
        __m512d sum = b[c];
        for (int j = c + 1; j < K; j++)
            sum = _mm512_fnmadd_pd(A[c][j], b[j], sum);
        b[c] = _mm512_mul_pd(sum, inv[c]);
    }
    return true;
}

template <int K, bool GATH>
bool velocities(const StarGroup& g, int b0, int b1, const double* x, double* v) {
    for (int b = b0; b < b1; b++) {
        const int32_t* idx = &g.idx3[b * (K + 1) * 8];
        const double* w = &g.w[b * (K + 1) * 8];
        const __m256i ic = _mm256_load_si256((const __m256i*) idx);
        const __m512d wc = _mm512_load_pd(w);
        __m512d xc[3], vc[3], s[K][3], vl[K][3], A[K][K], rhs[K];
        if constexpr (GATH) {
            for (int c = 0; c < 3; c++) {
                xc[c] = _mm512_i32gather_pd(ic, x + c, 8);
                vc[c] = _mm512_i32gather_pd(ic, v + c, 8);
            }
        }
        else {
            load3x8<1>(x, idx, xc[0], xc[1], xc[2]);
            load3x8<1>(v, idx, vc[0], vc[1], vc[2]);
        }
        for (int a = 0; a < K; a++) {
            __m512d xl[3], dv[3];
            if constexpr (GATH) {
                const __m256i il = _mm256_load_si256((const __m256i*) (idx + 8 * (a + 1)));
                for (int c = 0; c < 3; c++) {
                    xl[c] = _mm512_i32gather_pd(il, x + c, 8);
                    vl[a][c] = _mm512_i32gather_pd(il, v + c, 8);
                }
            }
            else {
                load3x8<1>(x, idx + 8 * (a + 1), xl[0], xl[1], xl[2]);
                load3x8<1>(v, idx + 8 * (a + 1), vl[a][0], vl[a][1], vl[a][2]);
            }
            for (int c = 0; c < 3; c++) {
                s[a][c] = _mm512_sub_pd(xl[c], xc[c]);
                dv[c] = _mm512_sub_pd(vl[a][c], vc[c]);
            }
            rhs[a] = _mm512_sub_pd(_mm512_setzero_pd(), dot(dv, s[a]));
        }
        for (int a = 0; a < K; a++)
            for (int c = 0; c < K; c++) {
                const __m512d m = a == c ? _mm512_add_pd(wc, _mm512_load_pd(w + 8 * (a + 1))) : wc;
                A[a][c] = _mm512_mul_pd(dot(s[a], s[c]), m);
            }
        if (!solve<K>(A, rhs))
            return false;
        __m512d shift[3] = {_mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd()};
        for (int a = 0; a < K; a++) {
            const __m256i il = _mm256_load_si256((const __m256i*) (idx + 8 * (a + 1)));
            const __m512d fl = _mm512_mul_pd(rhs[a], _mm512_load_pd(w + 8 * (a + 1))), fc = _mm512_mul_pd(rhs[a], wc);
            for (int c = 0; c < 3; c++) {
                _mm512_i32scatter_pd(v + c, il, _mm512_fmadd_pd(s[a][c], fl, vl[a][c]), 8);
                shift[c] = _mm512_fmadd_pd(s[a][c], fc, shift[c]);
            }
        }
        for (int c = 0; c < 3; c++)
            _mm512_i32scatter_pd(v + c, ic, _mm512_sub_pd(vc[c], shift[c]), 8);
    }
    return true;
}

template <int K, bool GATH>
bool positions(const StarGroup& g, int b0, int b1, const double* x, double* xp) {
    for (int b = b0; b < b1; b++) {
        const int32_t* idx = &g.idx3[b * (K + 1) * 8];
        const double* w = &g.w[b * (K + 1) * 8];
        const double* d2 = &g.d2[b * K * 8];
        const __m256i ic = _mm256_load_si256((const __m256i*) idx);
        const __m512d wc = _mm512_load_pd(w);
        __m512d xc[3], pc[3], s[K][3], p0[K][3], wl[K], lam[K];
        if constexpr (GATH) {
            for (int c = 0; c < 3; c++) {
                xc[c] = _mm512_i32gather_pd(ic, x + c, 8);
                pc[c] = _mm512_i32gather_pd(ic, xp + c, 8);
            }
        }
        else {
            load3x8<1>(x, idx, xc[0], xc[1], xc[2]);
            load3x8<1>(xp, idx, pc[0], pc[1], pc[2]);
        }
        for (int a = 0; a < K; a++) {
            __m512d xl[3];
            if constexpr (GATH) {
                const __m256i il = _mm256_load_si256((const __m256i*) (idx + 8 * (a + 1)));
                for (int c = 0; c < 3; c++) {
                    xl[c] = _mm512_i32gather_pd(il, x + c, 8);
                    p0[a][c] = _mm512_i32gather_pd(il, xp + c, 8);
                }
            }
            else {
                load3x8<1>(x, idx + 8 * (a + 1), xl[0], xl[1], xl[2]);
                load3x8<1>(xp, idx + 8 * (a + 1), p0[a][0], p0[a][1], p0[a][2]);
            }
            for (int c = 0; c < 3; c++)
                s[a][c] = _mm512_sub_pd(xl[c], xc[c]);
            wl[a] = _mm512_load_pd(w + 8 * (a + 1));
            lam[a] = _mm512_setzero_pd();
        }
        __m512d shift[3];
        for (int it = 0;; it++) {  // up to 50 updates; the exit pass leaves shift matching the final lam
            // x'_l - x'_c = (xp_l + s_l lam_l w_l) - (xp_c - w_c sum_b s_b lam_b)
            for (int c = 0; c < 3; c++) {
                shift[c] = _mm512_setzero_pd();
                for (int a = 0; a < K; a++)
                    shift[c] = _mm512_fmadd_pd(s[a][c], _mm512_mul_pd(wc, lam[a]), shift[c]);
            }
            __m512d r[K][3], A[K][K], gk[K];
            __mmask8 done = 0xff;
            for (int a = 0; a < K; a++) {
                const __m512d f = _mm512_mul_pd(lam[a], wl[a]);
                for (int c = 0; c < 3; c++)
                    r[a][c] = _mm512_add_pd(_mm512_fmadd_pd(s[a][c], f, _mm512_sub_pd(p0[a][c], pc[c])), shift[c]);
                const __m512d d = _mm512_load_pd(d2 + 8 * a);
                gk[a] = _mm512_sub_pd(dot(r[a], r[a]), d);
                done &= _mm512_cmp_pd_mask(_mm512_abs_pd(gk[a]), _mm512_mul_pd(d, _mm512_set1_pd(1e-12)), _CMP_LT_OQ);
            }
            if (done == 0xff || it == 50)
                break;
            for (int a = 0; a < K; a++) {
                gk[a] = _mm512_sub_pd(_mm512_setzero_pd(), gk[a]);
                for (int c = 0; c < K; c++) {
                    const __m512d m = a == c ? _mm512_add_pd(wc, wl[a]) : wc;
                    A[a][c] = _mm512_mul_pd(_mm512_mul_pd(dot(r[a], s[c]), m), _mm512_set1_pd(2.0));
                }
            }
            if (!solve<K>(A, gk))
                return false;
            for (int a = 0; a < K; a++)
                lam[a] = _mm512_mask_add_pd(lam[a], (__mmask8) ~done, lam[a], gk[a]);
        }
        for (int a = 0; a < K; a++) {
            const __m256i il = _mm256_load_si256((const __m256i*) (idx + 8 * (a + 1)));
            const __m512d f = _mm512_mul_pd(lam[a], wl[a]);
            for (int c = 0; c < 3; c++)
                _mm512_i32scatter_pd(xp + c, il, _mm512_fmadd_pd(s[a][c], f, p0[a][c]), 8);
        }
        for (int c = 0; c < 3; c++)
            _mm512_i32scatter_pd(xp + c, ic, _mm512_sub_pd(pc[c], shift[c]), 8);
    }
    return true;
}

using Solver = bool (*)(const StarGroup&, int, int, const double*, double*);

} // namespace

void FastGB::gaussiansAvx512(uint64_t* rng, double* out, int n) {
    __m512i s[4];
    for (int k = 0; k < 4; k++)
        s[k] = _mm512_loadu_si512(rng + 8 * k);
    for (int count = 0; count < n;) {  // Marsaglia polar method; accepted pairs are compressed to the front
        const __m512d u = uniform(s), v = uniform(s);
        const __m512d q = _mm512_fmadd_pd(u, u, _mm512_mul_pd(v, v));
        const __mmask8 ok = _mm512_cmp_pd_mask(q, _mm512_set1_pd(1.0), _CMP_LT_OQ)
                            & _mm512_cmp_pd_mask(q, _mm512_setzero_pd(), _CMP_GT_OQ);
        const __m512d f = _mm512_sqrt_pd(_mm512_div_pd(_mm512_mul_pd(_mm512_set1_pd(-2.0), log_pd(q)), q));
        _mm512_storeu_pd(out + count, _mm512_maskz_compress_pd(ok, _mm512_mul_pd(u, f)));
        count += __builtin_popcount(ok);
        _mm512_storeu_pd(out + count, _mm512_maskz_compress_pd(ok, _mm512_mul_pd(v, f)));
        count += __builtin_popcount(ok);
    }
    for (int k = 0; k < 4; k++)
        _mm512_storeu_si512(rng + 8 * k, s[k]);
}

bool FastGB::starVelocitiesAvx512(const StarGroup& g, int b0, int b1, const double* x, double* v) {
    static const Solver gath[] = {velocities<1, true>, velocities<2, true>, velocities<3, true>, velocities<4, true>,
                                  velocities<5, true>, velocities<6, true>, velocities<7, true>, velocities<8, true>};
    static const Solver load[] = {velocities<1, false>, velocities<2, false>, velocities<3, false>, velocities<4, false>,
                                  velocities<5, false>, velocities<6, false>, velocities<7, false>, velocities<8, false>};
    return (isIcxCpu() ? load : gath)[g.k - 1](g, b0, b1, x, v);
}

bool FastGB::starPositionsAvx512(const StarGroup& g, int b0, int b1, const double* x, double* xp) {
    static const Solver gath[] = {positions<1, true>, positions<2, true>, positions<3, true>, positions<4, true>,
                                  positions<5, true>, positions<6, true>, positions<7, true>, positions<8, true>};
    static const Solver load[] = {positions<1, false>, positions<2, false>, positions<3, false>, positions<4, false>,
                                  positions<5, false>, positions<6, false>, positions<7, false>, positions<8, false>};
    return (isIcxCpu() ? load : gath)[g.k - 1](g, b0, b1, x, xp);
}
