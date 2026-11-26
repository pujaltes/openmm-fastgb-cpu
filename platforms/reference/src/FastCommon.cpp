// Compiled with baseline flags (no FMA): ExactGeometry must reproduce OpenMM Reference's double arithmetic.
#include "FastCommon.h"
#include "FastGBForce.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <cmath>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

// std::nearbyint (default rounding mode) for |x| < 2^52 as plain arithmetic: no libm call (this TU has no SSE4.1
// roundsd), and GCC vectorises it. Adding and removing 2^52 rounds |x| to an integer, ties to even; copysign keeps -0.
static inline double nearbyintInline(double x) {
    return copysign((fabs(x) + 0x1p52) - 0x1p52, x);
}

// Anchor shifts (minimum image if periodic) and squared bounding-box gaps from cluster ci to every cj >= ci, the same
// operations as pair by pair; arithmetic only and restrict pointers, so GCC vectorises the loop. (An AVX-512 clone gained
// nothing: the divisions bound it, at the same rate per element.)
template <bool PER>
static void shiftsAndGaps(int ci, int nc, const double* L, const double* __restrict anchor,
                          const double* __restrict cen, const double* __restrict half, double* __restrict shift,
                          double* __restrict gap2) {
    for (int cj = ci; cj < nc; cj++) {
        double g2 = 0;
        for (int k = 0; k < 3; k++) {
            const double *a = anchor + k * nc, *c = cen + k * nc, *h = half + k * nc;
            double sh = a[cj] - a[ci];
            if (PER)
                sh -= L[k] * nearbyintInline(sh / L[k]);
            double dc = (sh + c[cj]) - c[ci];  // between the box centres, in i's frame
            if (PER)
                dc -= L[k] * nearbyintInline(dc / L[k]);
            const double g = fabs(dc) - h[ci] - h[cj], gp = 0.5 * (g + fabs(g));  // max(g, 0) for finite g
            g2 += gp * gp;
            shift[k * nc + cj] = sh;
        }
        gap2[cj] = g2;
    }
}

double ExactGeometry::r(int i, int j) const {
    const Vec3& a = (*pos)[i];
    const Vec3& b = (*pos)[j];
    Vec3 diff = b - a;
    if (periodic) {
        diff -= box[2] * floor(diff[2] / box[2][2] + 0.5);
        diff -= box[1] * floor(diff[1] / box[1][1] + 0.5);
        diff -= box[0] * floor(diff[0] / box[0][0] + 0.5);
    }
    return sqrt(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]);
}

double ExactGeometry::r2(int i, int j) const {
    Vec3 diff = (*pos)[j] - (*pos)[i];
    if (periodic) {
        diff -= box[2] * floor(diff[2] / box[2][2] + 0.5);
        diff -= box[1] * floor(diff[1] / box[1][1] + 0.5);
        diff -= box[0] * floor(diff[0] / box[0][0] + 0.5);
    }
    return diff.dot(diff);
}

bool ExactGeometry::neckOn(int i, int j, double or_i, double or_j, double offset, double neckCut) const {
    const double radius1 = or_i + offset, radius2 = or_j + offset;
    return radius1 + radius2 + neckCut - r(i, j) >= 0.0;
}

void ExactGeometry::ivdw(double r, double or1, double sr2, double& T, double& dT) {
    T = dT = 0.0;
    if (r + sr2 - or1 >= 0.0) {
        const double U = r + sr2, D = fabs(r - sr2), L = max(or1, D);
        const double dD = (r - sr2 >= 0.0 ? 1.0 : 0.0) * 2.0 - 1.0;
        const double dL = (or1 - D >= 0.0) ? 0.0 : dD;
        const double iL = 1.0 / L, iU = 1.0 / U, lg = log(L / U);
        const double a = r - sr2 * sr2 / r, b = iU * iU - iL * iL;
        T = 0.5 * (iL - iU + 0.25 * a * b + 0.5 * lg / r);
        const double da = 1.0 + sr2 * sr2 / (r * r);
        const double db = -2.0 * iU * iU * iU + 2.0 * iL * iL * iL * dL;
        dT = 0.5 * (-dL * iL * iL + iU * iU + 0.25 * (da * b + a * db) + 0.5 * ((dL * iL - iU) / r - lg / (r * r)));
    }
}

void FastStatic::init(const GBSetup& setup, int tableStrideMin) {
    s = setup;
    n = s.numParticles;
    nc = (n + CL - 1) / CL;
    npad = nc * CL;
    periodic = s.method == FastGBForce::CutoffPeriodic;
    cutoff = s.method != FastGBForce::NoCutoff;
    rc2 = cutoff ? (float) (s.cutoff * s.cutoff) : INFINITY;
    gbRc = s.cutInclusive ? nextafter(s.cutoff, INFINITY) : s.cutoff;
    bandR2 = cutoff ? (float) (1e-5 * s.cutoff * s.cutoff) : 0.0f;
    nr = max(s.numRadii, tableStrideMin);
    q.assign(npad, 0.0f);
    orr.assign(npad, 1.0f);
    sr.assign(npad, 0.0f);
    absSr.assign(npad, 0.0f);
    rad.assign(npad, 1.0f);
    ri.assign(npad, 0);
    riStride.assign(npad, 0);
    valid.assign(nc, 0);
    float maxRad = 0;
    clOr.assign(nc, 0.0f);
    clSr.assign(nc, 0.0f);
    for (int i = 0; i < n; i++) {
        q[i] = (float) s.charge[i];
        orr[i] = (float) s.offsetRadius[i];
        sr[i] = (float) s.scaledRadius[i];
        absSr[i] = fabsf(sr[i]);
        rad[i] = (float) (s.offsetRadius[i] + s.offset);
        ri[i] = s.radiusIndex[i];
        riStride[i] = s.radiusIndex[i] * nr;
        valid[i / CL] |= (uint16_t) (1u << (i % CL));
        maxRad = max(maxRad, rad[i]);
        clOr[i / CL] = max(clOr[i / CL], orr[i]);
        clSr[i / CL] = max(clSr[i / CL], absSr[i]);
    }
    m0.assign(nr * nr, 0.0f);
    d0.assign(nr * nr, 0.0f);
    for (int y = 0; y < s.numRadii; y++)
        for (int x = 0; x < s.numRadii; x++) {
            m0[x + nr * y] = (float) s.m0[x + s.numRadii * y];
            d0[x + nr * y] = (float) s.d0[x + s.numRadii * y];
        }
    neckCut = (float) s.neckCut;
    neckScale = (float) s.neckScale;
    rNeckMax = 2 * maxRad + neckCut;
    clFar4.resize(nc);
    clFar3.resize(nc);
    clFar2.resize(nc);
    for (int c = 0; c < nc; c++) {
        clFar4[c] = clSr[c] / sqrtf(SERIES4_UMAX) * 1.001f + 1e-4f;
        clFar3[c] = clSr[c] / sqrtf(SERIES3_UMAX) * 1.001f + 1e-4f;
        clFar2[c] = clSr[c] / sqrtf(SERIES2_UMAX) * 1.001f + 1e-4f;
    }
    // B can't be computed from a NaN; keep padding atoms well-defined but they never interact.
    epsIn = 1.0 / s.soluteDielectric;
    epsOutInv = 1.0 / s.solventDielectric;
}

void FastStep::prepare(const FastStatic& st, const vector<Vec3>& pos, const Vec3* box) {
    setup(st, pos, box);
    image(st, 0, st.nc);
    numPairsInTiles = build(st, 0, st.nc, tiles, shift, gap2);
}

void FastStep::setup(const FastStatic& st, const vector<Vec3>& pos, const Vec3* box) {
    const int nc = st.nc;
    xf.resize(st.npad);
    yf.resize(st.npad);
    zf.resize(st.npad);
    xd.resize(st.npad);
    yd.resize(st.npad);
    zd.resize(st.npad);
    anchor.resize(3 * nc);
    cen.resize(3 * nc);
    half.resize(3 * nc);
    exact.pos = &pos;
    exact.periodic = st.periodic;
    if (st.periodic) {
        for (int k = 0; k < 3; k++) {
            exact.box[k] = box[k];
            L[k] = box[k][k];
            Lf[k] = (float) L[k];
            invLf[k] = (float) (1.0 / L[k]);
        }
    }
}

void FastStep::image(const FastStatic& st, int c0, int c1) {
    const int nc = st.nc;
    const vector<Vec3>& pos = *exact.pos;
    // Re-image every cluster around its first atom (input may be wrapped atom by atom).
    for (int c = c0; c < c1; c++) {
        const int first = c * CL;
        const Vec3 A = pos[first];
        double mn[3] = {0, 0, 0}, mx[3] = {0, 0, 0};
        for (int l = 0; l < CL; l++) {
            const int i = first + l;
            double d[3] = {0, 0, 0};
            if (i < st.n) {
                for (int k = 0; k < 3; k++) {
                    d[k] = pos[i][k] - A[k];
                    if (st.periodic)
                        d[k] -= L[k] * nearbyintInline(d[k] / L[k]);
                    mn[k] = min(mn[k], d[k]);
                    mx[k] = max(mx[k], d[k]);
                }
            }
            xd[i] = d[0];
            yd[i] = d[1];
            zd[i] = d[2];
            xf[i] = (float) d[0];
            yf[i] = (float) d[1];
            zf[i] = (float) d[2];
        }
        for (int k = 0; k < 3; k++) {
            anchor[k * nc + c] = A[k];
            cen[k * nc + c] = 0.5 * (mn[k] + mx[k]);
            half[k * nc + c] = 0.5 * (mx[k] - mn[k]);
        }
    }
}

void FastStep::tileShiftD(const FastStatic& st, int ci, int cj, double s[3]) const {
    const int nc = st.nc;
    for (int k = 0; k < 3; k++) {
        double sh = anchor[k * nc + cj] - anchor[k * nc + ci];
        if (st.periodic)
            sh -= L[k] * nearbyintInline(sh / L[k]);
        s[k] = sh;
    }
}

size_t FastStep::build(const FastStatic& st, int ci0, int ci1, vector<Tile>& out, vector<double>& shift,
                       vector<double>& gap2) const {
    const int nc = st.nc;
    shift.resize(3 * nc);
    gap2.resize(nc);
    // Tile list from bounding boxes (exact, no skin; conservative margin for float rounding).
    out.clear();
    size_t pairs = 0;
    const double margin = 1e-3;
    const double rc = st.cutoff ? st.s.cutoff + margin : INFINITY;
    const double rNeck = st.s.neck ? st.rNeckMax + margin : 0.0;  // no neck: no neck tiles
    for (int ci = ci0; ci < ci1; ci++) {
        (st.periodic ? shiftsAndGaps<true> : shiftsAndGaps<false>)(ci, nc, L, anchor.data(), cen.data(), half.data(),
                                                                    shift.data(), gap2.data());
        for (int cj = ci; cj < nc; cj++) {
            if (ci != cj && gap2[cj] >= rc * rc)
                continue;
            Tile& t = out.emplace_back();
            t.ci = ci;
            t.cj = cj;
            t.sx = (float) shift[cj];
            t.sy = (float) shift[nc + cj];
            t.sz = (float) shift[2 * nc + cj];
            t.neck = gap2[cj] < rNeck * rNeck;
            // A pair needs the double closed form if r < or_i + |s_j| or u = (s_j/r)^2 > SERIES_UMAX (bounds from the
            // two clusters' largest or and |s|); the degree-4 series holds for u <= SERIES4_UMAX.
            const float s = max(st.clSr[ci], st.clSr[cj]);
            static_assert(SERIES_UMAX == 0.25f, "s / sqrt(SERIES_UMAX) = 2 s");
            const double rClose = max(max(st.clOr[ci] + st.clSr[cj], st.clOr[cj] + st.clSr[ci]), 2 * s) * 1.001f + 1e-4f
                                  + margin;
            const double rFar4 = max(st.clFar4[ci], st.clFar4[cj]);
            t.close = gap2[cj] < rClose * rClose;
            t.far4 = gap2[cj] >= rFar4 * rFar4 && !t.neck && !t.close;
            t.inner = 0;
            if (!t.neck && !t.close) {
                const double rFar2 = max(st.clFar2[ci], st.clFar2[cj]);
                const double rFar3 = max(st.clFar3[ci], st.clFar3[cj]);
                t.obcSeries = gap2[cj] >= rFar2 * rFar2 ? 2 : (gap2[cj] >= rFar3 * rFar3 ? 1 : 0);
            }
            else
                t.obcSeries = 0;
            // pair displacements lie within (shift + cen_j - cen_i) +- (half_i + half_j); far from L/2, every lane's
            // minimum image is the tile shift's (float rounding is ~1e-7 L)
            bool w = false;
            for (int k = 0; k < 3 && st.periodic; k++)
                w |= fabs((shift[k * nc + cj] + cen[k * nc + cj]) - cen[k * nc + ci]) + half[k * nc + ci] +
                     half[k * nc + cj] >= 0.5 * (1 - 1e-5) * L[k];
            t.wrap = w;
            pairs += ci == cj ? CL * (CL - 1) / 2 : CL * CL;
        }
    }
    return pairs;
}
