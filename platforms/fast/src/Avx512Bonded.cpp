// AVX-512 (double) bonded terms for FastBondedForce: 8 angles / 8 torsion quartets per vector, same formulas and
// conventions as the Reference platform (see platforms/reference/src/BondedKernel.cpp for the scalar version).
// Torsions: per quartet E = sum_t k_t (1 + cos(n_t phi - delta_t)) = C + sum_m (A_m cos m phi + B_m sin m phi), with
// A_m = sum_{n_t=m} k_t cos delta_t, B_m = sum_{n_t=m} k_t sin delta_t, so all lanes share one structure.
#include "Avx512Math.h"
#include "BondedData.h"
#include "mt/Pool.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>

using namespace FastGB;
using namespace OpenMM;

namespace {

struct V3 { __m512d x, y, z; };  // one 3-vector per lane

inline V3 operator-(V3 a, V3 b) { return {_mm512_sub_pd(a.x, b.x), _mm512_sub_pd(a.y, b.y), _mm512_sub_pd(a.z, b.z)}; }
inline V3 operator+(V3 a, V3 b) { return {_mm512_add_pd(a.x, b.x), _mm512_add_pd(a.y, b.y), _mm512_add_pd(a.z, b.z)}; }
inline V3 operator*(__m512d s, V3 a) { return {_mm512_mul_pd(s, a.x), _mm512_mul_pd(s, a.y), _mm512_mul_pd(s, a.z)}; }
inline V3 neg(V3 a) { return V3{_mm512_setzero_pd(), _mm512_setzero_pd(), _mm512_setzero_pd()} - a; }
inline V3 cross(V3 a, V3 b) {
    return {_mm512_sub_pd(_mm512_mul_pd(a.y, b.z), _mm512_mul_pd(a.z, b.y)),
            _mm512_sub_pd(_mm512_mul_pd(a.z, b.x), _mm512_mul_pd(a.x, b.z)),
            _mm512_sub_pd(_mm512_mul_pd(a.x, b.y), _mm512_mul_pd(a.y, b.x))};
}
inline __m512d dot(V3 a, V3 b) {
    return _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(a.x, b.x), _mm512_mul_pd(a.y, b.y)), _mm512_mul_pd(a.z, b.z));
}

// 1 / sqrt(x) to about 1 ulp for normal x: 14-bit estimate and two Newton steps, on the FMA ports instead of the divider
// (rcp_pd likewise for 1 / x)
inline __m512d rsqrt(__m512d x) {
    __m512d y = _mm512_rsqrt14_pd(x);
    for (int i = 0; i < 2; i++) {  // y += y / 2 (1 - x y^2)
        const __m512d e = _mm512_fnmadd_pd(_mm512_mul_pd(x, y), y, _mm512_set1_pd(1.0));
        y = _mm512_fmadd_pd(_mm512_mul_pd(_mm512_set1_pd(0.5), y), e, y);
    }
    return y;
}

// The atoms idx[0..7] from the rows of P4 (SPR: 3-cycle vgatherdpd; ICX: 8 loads + 11 shuffles)
template <bool USE_GATHER>
inline V3 load8(const double* P4, const int32_t* idx) {
    V3 v;
    if constexpr (USE_GATHER) {
        const __m256i i4 = _mm256_slli_epi32(_mm256_load_si256((const __m256i*) idx), 2);
        v.x = _mm512_i32gather_pd(i4, P4, 8);
        v.y = _mm512_i32gather_pd(i4, P4 + 1, 8);
        v.z = _mm512_i32gather_pd(i4, P4 + 2, 8);
    }
    else
        load3x8<4>(P4, idx, v.x, v.y, v.z);
    return v;
}

// Adds lane l of f to row idx[l] of F4, l = 0..7, one row at a time (an atom can occur in several lanes).
inline void add8(double* F4, const int32_t* idx, V3 f) {
    const __m512d xy0 = _mm512_unpacklo_pd(f.x, f.y), xy1 = _mm512_unpackhi_pd(f.x, f.y);  // x y of lanes 0 2 4 6, 1 3 5 7
    const __m512d z0 = _mm512_unpacklo_pd(f.z, _mm512_setzero_pd()), z1 = _mm512_unpackhi_pd(f.z, _mm512_setzero_pd());
    const __m512i lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    const __m512d r[4] = {_mm512_permutex2var_pd(xy0, lo, z0), _mm512_permutex2var_pd(xy1, lo, z1),
                          _mm512_permutex2var_pd(xy0, hi, z0), _mm512_permutex2var_pd(xy1, hi, z1)};  // rows 0|2, 1|3, 4|6, 5|7
#pragma GCC unroll 8
    for (int l = 0; l < 8; l++) {
        const __m512d v = r[l / 4 * 2 + l % 2];
        double* row = F4 + 4 * idx[l];
        const __m256d f = l / 2 % 2 ? _mm512_extractf64x4_pd(v, 1) : _mm512_castpd512_pd256(v);
        _mm256_store_pd(row, _mm256_add_pd(_mm256_load_pd(row), f));
    }
}

// acos(x), clamped as the Reference platform does (x >= 1: 0, x <= -1: pi): fdlibm's __ieee754_acos (< 1 ulp; libm's
// acos is correctly rounded), all three ranges computed and blended.
inline __m512d acosv(__m512d x) {
    const __m512d one = _mm512_set1_pd(1.0), half = _mm512_set1_pd(0.5);
    const __m512d pio2_hi = _mm512_set1_pd(1.57079632679489655800e+00), pio2_lo = _mm512_set1_pd(6.12323399573676603587e-17);
    const __m512d ax = _mm512_abs_pd(x);
    const __mmask8 small = _mm512_cmp_pd_mask(ax, half, _CMP_LT_OQ), neg = _mm512_cmp_pd_mask(x, _mm512_setzero_pd(), _CMP_LT_OQ);
    const __m512d z = _mm512_mask_mul_pd(_mm512_mul_pd(_mm512_sub_pd(one, ax), half), small, x, x);
    __m512d p = _mm512_set1_pd(3.47933107596021167570e-05), q = _mm512_set1_pd(7.70381505559019352791e-02);
    for (double c : {7.91534994289814532176e-04, -4.00555345006794114027e-02, 2.01212532134862925881e-01,
                     -3.25565818622400915405e-01, 1.66666666666666657415e-01})
        p = _mm512_fmadd_pd(p, z, _mm512_set1_pd(c));
    for (double c : {-6.88283971605453293030e-01, 2.02094576023350569471e+00, -2.40339491173441421878e+00, 1.0})
        q = _mm512_fmadd_pd(q, z, _mm512_set1_pd(c));
    const __m512d r = _mm512_mul_pd(_mm512_mul_pd(p, z), rcp_pd(q));
    const __m512d s = _mm512_sqrt_pd(z);
    const __m512d df = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(s), _mm512_set1_epi64(~0xffffffffLL)));
    const __m512d c = _mm512_mul_pd(_mm512_fnmadd_pd(df, df, z), rcp_pd(_mm512_add_pd(s, df)));
    const __m512d pos = _mm512_mul_pd(_mm512_set1_pd(2.0), _mm512_add_pd(df, _mm512_fmadd_pd(r, s, c)));
    const __m512d negv = _mm512_fnmadd_pd(_mm512_set1_pd(2.0), _mm512_add_pd(s, _mm512_fmsub_pd(r, s, pio2_lo)),
                                          _mm512_set1_pd(M_PI));
    const __m512d mid = _mm512_sub_pd(pio2_hi, _mm512_sub_pd(x, _mm512_fnmadd_pd(x, r, pio2_lo)));
    __m512d a = _mm512_mask_mov_pd(_mm512_mask_mov_pd(pos, neg, negv), small, mid);
    a = _mm512_mask_mov_pd(a, _mm512_cmp_pd_mask(x, one, _CMP_GE_OQ), _mm512_setzero_pd());
    return _mm512_mask_mov_pd(a, _mm512_cmp_pd_mask(x, _mm512_set1_pd(-1.0), _CMP_LE_OQ), _mm512_set1_pd(M_PI));
}

// Angles [a0, a1) and torsions [t0, t1) (a0, t0 multiples of BONDED_STEP): adds their forces to F4, returns their energy.
// Each step takes U = BONDED_STEP / 8 vectors and every statement block runs over all of them, so their long dependency
// chains (sqrt, division, acos) overlap.
template <bool USE_GATHER>
double terms(const BondedData& b, const double* P4, double* F4, int a0, int a1, int t0, int t1) {
    constexpr int U = BONDED_STEP / 8;
    __m512d energy = _mm512_setzero_pd();
    const __m512d zero = _mm512_setzero_pd();
    auto valid = [](int left) { return (__mmask8) ((1u << std::clamp(left, 0, 8)) - 1); };
    // ---- angles (ReferenceAngleBondIxn): d0 = r_B - r_A, d1 = r_B - r_C ----
    for (int q0 = a0; q0 < a1; q0 += BONDED_STEP) {
        V3 d0[U], d1[U], p[U];
        __m512d r0[U], r1[U], irp[U], cosine[U], dEdR[U];
        for (int u = 0; u < U; u++) {
            const int q = q0 + 8 * u;
            const V3 B = load8<USE_GATHER>(P4, &b.aB[q]);
            d0[u] = B - load8<USE_GATHER>(P4, &b.aA[q]);
            d1[u] = B - load8<USE_GATHER>(P4, &b.aC[q]);
            p[u] = cross(d0[u], d1[u]);
            r0[u] = dot(d0[u], d0[u]);
            r1[u] = dot(d1[u], d1[u]);
        }
        for (int u = 0; u < U; u++) {
            irp[u] = rsqrt(_mm512_max_pd(dot(p[u], p[u]), _mm512_set1_pd(1.0e-12)));  // 1 / max(|p|, 1e-6)
            cosine[u] = _mm512_div_pd(dot(d0[u], d1[u]), _mm512_sqrt_pd(_mm512_mul_pd(r0[u], r1[u])));
        }
        for (int u = 0; u < U; u++) {
            const int q = q0 + 8 * u;
            const __m512d delta = _mm512_sub_pd(acosv(cosine[u]), _mm512_load_pd(&b.aTheta0[q]));
            dEdR[u] = _mm512_mul_pd(_mm512_load_pd(&b.aK[q]), delta);
            energy = _mm512_mask_add_pd(energy, valid(a1 - q), energy,
                                        _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(0.5), dEdR[u]), delta));
        }
        for (int u = 0; u < U; u++) {
            const int q = q0 + 8 * u;
            // 1 / (r0 rp) = r1 w, 1 / (r1 rp) = r0 w
            const __m512d w = _mm512_mul_pd(irp[u], rcp_pd(_mm512_mul_pd(r0[u], r1[u])));
            const __m512d termA = _mm512_mul_pd(dEdR[u], _mm512_mul_pd(r1[u], w));
            const __m512d termC = _mm512_mul_pd(_mm512_sub_pd(zero, dEdR[u]), _mm512_mul_pd(r0[u], w));
            const V3 f0 = termA * cross(d0[u], p[u]), f2 = termC * cross(d1[u], p[u]);
            add8(F4, &b.aA[q], f0);
            add8(F4, &b.aB[q], neg(f0 + f2));
            add8(F4, &b.aC[q], f2);
        }
    }
    // ---- torsions (ReferenceProperDihedralBond): v1 = r_A - r_B, v2 = r_C - r_B, v3 = r_C - r_D ----
    for (int q0 = t0; q0 < t1; q0 += BONDED_STEP) {
        V3 c1[U], c2[U];
        __m512d n1[U], n2[U], b2[U], v12[U], v32[U], v1c2[U], cosp[U], sinp[U], bn1[U], bn2[U], ff1[U], ff2[U], e[U], dE[U];
        for (int u = 0; u < U; u++) {
            const int q = q0 + 8 * u;
            const V3 B = load8<USE_GATHER>(P4, &b.tB[q]), C = load8<USE_GATHER>(P4, &b.tC[q]);
            const V3 v1 = load8<USE_GATHER>(P4, &b.tA[q]) - B, v2 = C - B, v3 = C - load8<USE_GATHER>(P4, &b.tD[q]);
            c1[u] = cross(v1, v2);
            c2[u] = cross(v2, v3);
            n1[u] = dot(c1[u], c1[u]);
            n2[u] = dot(c2[u], c2[u]);
            b2[u] = dot(v2, v2);
            v12[u] = dot(v1, v2);
            v32[u] = dot(v3, v2);
            v1c2[u] = dot(v1, c2[u]);
        }
        for (int u = 0; u < U; u++) {
            const __m512d ib = rsqrt(b2[u]), bl = _mm512_mul_pd(b2[u], ib), inv = rsqrt(_mm512_mul_pd(n1[u], n2[u]));
            cosp[u] = _mm512_mul_pd(dot(c1[u], c2[u]), inv);
            sinp[u] = _mm512_mul_pd(_mm512_mul_pd(v1c2[u], bl), inv);
            // bl / n1 = bl n2 inv^2, bl / n2 = bl n1 inv^2
            const __m512d binv2 = _mm512_mul_pd(bl, _mm512_mul_pd(inv, inv)), ib2 = _mm512_mul_pd(ib, ib);
            bn1[u] = _mm512_mul_pd(binv2, n2[u]);
            bn2[u] = _mm512_mul_pd(binv2, n1[u]);
            ff1[u] = _mm512_mul_pd(v12[u], ib2);
            ff2[u] = _mm512_mul_pd(v32[u], ib2);
        }
        __m512d cm[U], sm[U];  // cos(m phi), sin(m phi)
        for (int u = 0; u < U; u++) {
            cm[u] = cosp[u];
            sm[u] = sinp[u];
            e[u] = _mm512_load_pd(&b.tC0[q0 + 8 * u]);
            dE[u] = zero;
        }
        for (int m = 1; m <= b.maxM; m++)
            for (int u = 0; u < U; u++) {
                if (m > 1) {
                    const __m512d cn = _mm512_sub_pd(_mm512_mul_pd(cm[u], cosp[u]), _mm512_mul_pd(sm[u], sinp[u]));
                    sm[u] = _mm512_add_pd(_mm512_mul_pd(sm[u], cosp[u]), _mm512_mul_pd(cm[u], sinp[u]));
                    cm[u] = cn;
                }
                const __m512d A = _mm512_load_pd(&b.tAm[m - 1][q0 + 8 * u]), B = _mm512_load_pd(&b.tBm[m - 1][q0 + 8 * u]);
                e[u] = _mm512_add_pd(e[u], _mm512_add_pd(_mm512_mul_pd(A, cm[u]), _mm512_mul_pd(B, sm[u])));
                // d/dphi (A cos m phi + B sin m phi) = m (B cos m phi - A sin m phi)
                dE[u] = _mm512_add_pd(dE[u], _mm512_mul_pd(_mm512_set1_pd((double) m),
                                                           _mm512_sub_pd(_mm512_mul_pd(B, cm[u]), _mm512_mul_pd(A, sm[u]))));
            }
        for (int u = 0; u < U; u++) {
            const int q = q0 + 8 * u;
            energy = _mm512_mask_add_pd(energy, valid(t1 - q), energy, e[u]);
            const V3 f0 = _mm512_mul_pd(_mm512_sub_pd(zero, dE[u]), bn1[u]) * c1[u], f3 = _mm512_mul_pd(dE[u], bn2[u]) * c2[u];
            const V3 s = ff1[u] * f0 - ff2[u] * f3;
            add8(F4, &b.tA[q], f0);
            add8(F4, &b.tB[q], s - f0);
            add8(F4, &b.tC[q], neg(f3 + s));
            add8(F4, &b.tD[q], f3);
        }
    }
    return _mm512_reduce_add_pd(energy);
}

// Rows [i0, i1) of P4 from the Vec3 array P; adds rows [i0, i1) of F4 to the Vec3 array F.
void copyRows(const double* P, double* P4, int i0, int i1) {
    for (int i = i0; i < i1; i++)
        _mm256_store_pd(P4 + 4 * i, _mm256_maskz_loadu_pd(7, P + 3 * i));
}

void addRows(const double* F4, double* F, int i0, int i1) {
    for (int i = i0; i < i1; i++)
        for (int c = 0; c < 3; c++)
            F[3 * i + c] += F4[4 * i + c];
}

} // namespace

// One thread: today's path. More: thread t computes its terms into its own force array, then adds all threads' forces
// for a range of atoms in thread order.
double FastGB::bondedAvx512(BondedData& b, const std::vector<Vec3>& posv, std::vector<Vec3>& Fv) {
    const double* P = reinterpret_cast<const double*>(posv.data());
    double* F = reinterpret_cast<double*>(Fv.data());
    const int n = (int) posv.size();
    const int nt = b.threads;
    const bool useGather = !isIcxCpu();
    if (nt == 1) {
        copyRows(P, b.P4.data(), 0, n);
        std::fill(b.F4.begin(), b.F4.end(), 0.0);
        const double e = useGather ? terms<true>(b, b.P4.data(), b.F4.data(), 0, b.nAngles, 0, b.nQuartets)
                                   : terms<false>(b, b.P4.data(), b.F4.data(), 0, b.nAngles, 0, b.nQuartets);
        addRows(b.F4.data(), F, 0, n);
        return e;
    }
    if (b.share.empty()) {
        b.share.resize(nt);
        for (int t = 0; t < nt; t++) {
            BondedData::Share& s = b.share[t];
            s.a0 = b.nAngles * t / nt / BONDED_STEP * BONDED_STEP;
            s.a1 = t + 1 == nt ? b.nAngles : b.nAngles * (t + 1) / nt / BONDED_STEP * BONDED_STEP;
            s.q0 = b.nQuartets * t / nt / BONDED_STEP * BONDED_STEP;
            s.q1 = t + 1 == nt ? b.nQuartets : b.nQuartets * (t + 1) / nt / BONDED_STEP * BONDED_STEP;
            s.lo = n;
            s.hi = 0;
            for (int q = s.a0; q < s.a1; q++)
                for (int i : {b.aA[q], b.aB[q], b.aC[q]}) {
                    s.lo = std::min(s.lo, i);
                    s.hi = std::max(s.hi, i + 1);
                }
            for (int q = s.q0; q < s.q1; q++)
                for (int i : {b.tA[q], b.tB[q], b.tC[q], b.tD[q]}) {
                    s.lo = std::min(s.lo, i);
                    s.hi = std::max(s.hi, i + 1);
                }
            s.F.assign(4 * (n + 1), 0.0);
        }
    }
    auto body = [&](int t) {
        BondedData::Share& s = b.share[t];
        const int i0 = n * t / nt / 8 * 8, i1 = t + 1 == nt ? n : n * (t + 1) / nt / 8 * 8;
        copyRows(P, b.P4.data(), i0, i1);
        std::fill(s.F.begin() + 4 * std::min(s.lo, s.hi), s.F.begin() + 4 * s.hi, 0.0);
        mt::barrier(nt);
        s.e = useGather ? terms<true>(b, b.P4.data(), s.F.data(), s.a0, s.a1, s.q0, s.q1)
                        : terms<false>(b, b.P4.data(), s.F.data(), s.a0, s.a1, s.q0, s.q1);
        mt::barrier(nt);
        for (const BondedData::Share& u : b.share)
            addRows(u.F.data(), F, std::max(i0, u.lo), std::min(i1, u.hi));
    };
    mt::run(nt, body);
    double e = 0.0;
    for (const BondedData::Share& s : b.share)
        e += s.e;
    return e;
}
