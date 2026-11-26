#ifndef FASTGB_FASTCOMMON_H_
#define FASTGB_FASTCOMMON_H_

// Shared preparation for the float kernels (scalar and AVX-512): clusters of 16 atoms in index order, per-step
// re-imaging around each cluster's first atom, bounding boxes and the tile list, plus
// oracle-exact double-precision geometry for decisions at discontinuities (cutoff, neck step).
#include "GBEngine.h"
#include "openmm/Vec3.h"
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

namespace FastGB {

constexpr int CL = 16;  // cluster size = AVX-512 float lanes

template <class T>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() = default;
    template <class U> AlignedAllocator(const AlignedAllocator<U>&) {}
    T* allocate(size_t n) {
        void* p = std::aligned_alloc(64, ((n * sizeof(T) + 63) / 64) * 64);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t) { std::free(p); }
    template <class U> bool operator==(const AlignedAllocator<U>&) const { return true; }
    template <class U> bool operator!=(const AlignedAllocator<U>&) const { return false; }
};
template <class T> using AVec = std::vector<T, AlignedAllocator<T>>;

// Far-field Ivdw polynomials (tools/fit_series.py): for r >= or_i + |s_j| and u = (s_j/r)^2 <= SERIES_UMAX,
//   Ivdw = s^3/r^4 P(u),  dIvdw/dr = -s^3/r^5 Q(u).  Max rel. error 1.5e-10 (P), 8.7e-10 (Q) in double.
constexpr float SERIES_UMAX = 0.25f;
static const float SERIES_P[9] = {3.333333433e-01f, 3.999999762e-01f, 4.285745323e-01f, 4.443171024e-01f,
                                  4.571312964e-01f, 4.324792624e-01f, 6.541206241e-01f, -2.043132335e-01f,
                                  1.648933530e+00f};
static const float SERIES_Q[9] = {1.333333373e+00f, 2.399999380e+00f, 3.428644180e+00f, 4.441436768e+00f,
                                  5.516078949e+00f, 5.766481400e+00f, 1.196133423e+01f, -7.687353134e+00f,
                                  3.731847000e+01f};

// Far tiles (bounding-box gap g with (max|s|/g)^2 <= SERIES4_UMAX): degree 4, max rel. error 1e-9 (P), 3.4e-9 (Q).
constexpr float SERIES4_UMAX = 0.05f;
static const float SERIES4_P[5] = {3.333333433e-01f, 3.999996781e-01f, 4.286220074e-01f, 4.416368008e-01f, 5.172002316e-01f};
static const float SERIES4_Q[5] = {1.333333373e+00f, 2.399995565e+00f, 3.429288149e+00f, 4.404633522e+00f, 6.341253757e+00f};

// OBC-only shorter certified series (exact rel. err <= 9.1e-8 on both P and Q):
// Degree 3 on u <= 0.040 (P 3.0e-8, Q 9.0e-8), degree 2 on u <= 0.0095 (P 3.6e-8, Q 9.1e-8).
constexpr float SERIES3_UMAX = 0.040f;
static const float SERIES3_P[4] = {3.333333135e-01f, 4.000078142e-01f, 4.275964499e-01f, 4.828693271e-01f};
static const float SERIES3_Q[4] = {1.333333254e+00f, 2.400094509e+00f, 3.416763067e+00f, 4.909353733e+00f};
constexpr float SERIES2_UMAX = 0.0095f;
static const float SERIES2_P[3] = {3.333333433e-01f, 3.999771476e-01f, 4.349711239e-01f};
static const float SERIES2_Q[3] = {1.333333492e+00f, 2.399771214e+00f, 3.492683887e+00f};

// Distances exactly as OpenMM's Reference platform computes them (ReferenceForce::getDeltaR[Periodic]); defined in
// a translation unit compiled without FMA contraction so the double results are bitwise identical.
struct ExactGeometry {
    const std::vector<OpenMM::Vec3>* pos = nullptr;
    OpenMM::Vec3 box[3];
    bool periodic = false;
    double r(int i, int j) const;
    double r2(int i, int j) const;  // as the Reference neighbour list (NonbondedForce keeps r^2 <= rc^2)
    // Lepton: step(radius1+radius2+neckCut-r) with radius = or + offset
    bool neckOn(int i, int j, double or_i, double or_j, double offset, double neckCut) const;
    // closed-form Ivdw(r; or1, sr2) and d/dr in double (Lepton branch conventions), as the reference engine
    static void ivdw(double r, double or1, double sr2, double& T, double& dT);
};

struct FastStatic {  // per-System data
    GBSetup s;
    int n = 0, nc = 0, npad = 0;
    bool periodic = false, cutoff = false;
    float rc2 = 0, bandR2 = 0;        // r^2 < rc^2 test and its exactness band
    int nr = 0;                       // neck table stride (>= numRadii)
    AVec<float> q, orr, sr, absSr, rad, m0, d0;
    AVec<int32_t> ri, riStride;       // ri and ri*nr
    std::vector<uint16_t> valid;      // per-cluster mask of real atoms
    float neckCut = 0, neckScale = 0, rNeckMax = 0;
    // Per cluster: largest or and |s|, and the gap from which its pairs take the degree-4/3/2 series (FastStep::build)
    std::vector<float> clOr, clSr, clFar4, clFar3, clFar2;
    double epsIn = 0, epsOutInv = 0;
    double gbRc = 0;                  // GB pairs kept iff exact r < gbRc (cutInclusive: next double above the cutoff)
    void init(const GBSetup& setup, int tableStrideMin);
};

struct Tile {
    int ci, cj;
    float sx, sy, sz;     // anchor_j - anchor_i (minimum image), float
    uint8_t neck : 1;     // bounding boxes closer than the neck range
    uint8_t close : 1;    // bounding boxes closer than the close-pair range
    uint8_t far4 : 1;     // gap large enough for the degree-4 series
    uint8_t wrap : 1;     // periodic, and some pair may need another image (else the kernels skip the minimum image)
    uint8_t obcSeries : 2;// OBC only (!neck && !close): 0 = deg 8, 1 = deg 3 (u <= 0.04), 2 = deg 2 (u <= 0.0095)
    uint8_t inner : 1;    // every pair strictly inside cutoff - margin (off-diagonal, !wrap): skip cutoff/band checks
};
static_assert(sizeof(Tile) == 24, "compact 24-byte Tile");

struct FastStep {  // per-step data
    AVec<float> xf, yf, zf;   // coordinates relative to the cluster anchor
    AVec<double> xd, yd, zd;
    std::vector<double> anchor, cen, half;  // [k * nc + c]: cluster c's first atom, box centre, half extent along k
    std::vector<double> shift, gap2;        // tile build, from one cluster to each cj: shift [k * nc + cj], gap^2
    std::vector<Tile> tiles;
    double L[3] = {0, 0, 0};
    float Lf[3] = {0, 0, 0}, invLf[3] = {0, 0, 0};
    ExactGeometry exact;
    void prepare(const FastStatic& st, const std::vector<OpenMM::Vec3>& pos, const OpenMM::Vec3* box);
    size_t numPairsInTiles = 0;
    // prepare() in parts for threads: setup (one thread), then image() over cluster ranges, then build() over row
    // ranges [ci0, ci1) into `out` with the caller's scratch (returns the pair slots of its tiles).
    void setup(const FastStatic& st, const std::vector<OpenMM::Vec3>& pos, const OpenMM::Vec3* box);
    void image(const FastStatic& st, int c0, int c1);
    size_t build(const FastStatic& st, int ci0, int ci1, std::vector<Tile>& out, std::vector<double>& shift,
                 std::vector<double>& gap2) const;
    void tileShiftD(const FastStatic& st, int ci, int cj, double s[3]) const;
};

} // namespace FastGB

#endif
