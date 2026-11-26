#ifndef FASTGB_AVX512ENGINE_H_
#define FASTGB_AVX512ENGINE_H_

// impl="fast": AVX-512 GB kernel. Compiled with -march=x86-64-v4; never -ffast-math.
//
// Tiles of 16x16 atoms: the j cluster sits in the 16 lanes, the 16 i atoms are broadcast one at a time (Newton's third
// law, no scatters; i-side sums by a 16x16 transpose-reduction per <= 8 tiles). Pair maths in float; per-atom sums, energies and per-atom
// terms in double. Ivdw: degree-8 series in u = (s/r)^2 where valid, else a double closed form from double coordinates.
// Cutoff and neck-step membership inside a 1e-5 band are re-decided exactly as the Reference platform does.
//
// Avx512Engine.cpp: setup, pass sequence, profile. Avx512Born.cpp: passes A and C (Born integrals) and exactBatch.
// Avx512Pair.cpp: pass B. Avx512Energy.cpp: energy pass, exceptions. Avx512Math.h: SIMD maths and pair geometry.
//
// Threads (mt/Pool.h): thread t builds the tile rows of its range, then runs the passes over its share of all tiles
// (contiguous, equal estimated cost; for B and C from pass A's counts; cut at ci-run starts + multiples of HOLD tiles)
// and its excluded pairs and exceptions into private accumulators; per-atom steps and the reductions (in thread order,
// into thread 0's) split the atoms.
#include "FastCommon.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace FastGB {

constexpr int EXACT_STEP = 16;  // pairs per pass-A step of exactBatch()

// One thread's share of an evaluation.
struct alignas(64) Part {
    struct Seg { int q, k0, k1; };                          // tiles [k0, k1) of thread q
    int c0 = 0, c1 = 0, ci0 = 0, ci1 = 0, x0 = 0, x1 = 0;  // clusters (and their atoms), tile rows built, exceptions
    int nextCi[2] = {0, 0};                                 // tile rows to build in the next evaluation
    uint64_t buildCyc = 0;                                  // TSC cycles of its last build
    std::vector<Tile> tiles;                                // tile rows [ci0, ci1)
    std::vector<Tile> buck[6];                              // per-row class+inner buckets during OBC AVX-512 tile build
    std::vector<uint16_t> rows[2];                          // per tile: cost of pass A (estimated) / of B + C (pass A)
    AVec<float> cache;                                      // per tile, 2 CL x CL: pass A's 1/r (B, C), B's force (C)
    std::vector<uint16_t> masks;                            // per tile, 3 CL: pass A's pair masks for C and B (bornPass)
    std::vector<uint8_t> blocks;                            // per tile: pass A's row blocks with pairs, for B, C
    uint64_t sum[2] = {0, 0};                               // cost of its tiles (rows[0]) / pass-A share (rows[1])
    std::vector<Seg> seg[2];                                // its share of all threads' tiles: pass A / passes B, C
    std::vector<double> shift, gap2;                        // tile-build scratch
    AVec<double> I, dEdB, fx, fy, fz;                       // accumulators (thread 0's: the sums)
    std::vector<int> qI, qJ;                                // close pairs queued by bornPass for exactBatch()
    int qn = 0;
    std::vector<int> exI, exJ;                              // its excluded pairs (i < j)
    AVec<double> exP[8];                                    // their static parameters (SoA, padded to EXACT_STEP)
    // Their terms (pass A: T, pass C: forces) without a scatter: pair q's for atom i in slot q % exW, for atom j in
    // exW + q % exW of the ring exO; per 8-atom block from atom exA0, the rows of 8 slots exSlot[exRow[b], exRow[b + 1])
    // hold each atom's terms in pair order (padded with slot 2 exW, -0: adds nothing); a block is added once its
    // first exReady[b] pairs are done, before the ring reuses its slots.
    // exW grows with the longest exclusion (e.g. disulfide/cyclic bonds across a chain).
    int exA0 = 0, exW = 0;
    AVec<int32_t> exSlot;
    std::vector<int> exRow, exReady;
    AVec<double> exO[3];
    AVec<double> geo[2][6];                                 // exactBatch dx, dy, dz, r, dTij, dTji per pair (queue, excluded)
    double e[3] = {0, 0, 0};                                // energy: per atom, pairs, exceptions (+ dispersion: last thread)
    uint64_t nVec[2] = {0, 0}, nSlow[2] = {0, 0}, nNeck[2] = {0, 0}, pairs = 0;
    uint64_t runTsc = 0, waitTsc = 0;                       // FASTGB_PROFILE: its runPasses time, of it in barriers
};

class __attribute__((visibility("hidden"))) Avx512GBEngine : public GBEngine {
public:
    explicit Avx512GBEngine(const GBSetup& s);
    ~Avx512GBEngine();
    double compute(const std::vector<OpenMM::Vec3>& pos, const OpenMM::Vec3* box, std::vector<OpenMM::Vec3>& forces,
                   bool includeForces, bool includeEnergy) override;

private:
    // NECK: neckScale != 0 (else no neck tiles, no neck terms). OBC: GBSAOBCForce semantics (GBSetup::obc).
    template <bool PER, bool CUT, bool NECK, bool OBC>
    void runPasses(int t, std::vector<OpenMM::Vec3>& forces, bool includeForces, bool includeEnergy);
    template <bool PER, bool CUT, bool NECK, bool DERIV>
    void bornPass(Part& p, const Tile* t0, const Tile* t1, uint16_t* rows, float* cache, uint16_t* masks,
                  uint8_t* blocks);
    template <bool PER, bool CUT, bool NECK, bool DERIV, bool USE_RCP>
    __attribute__((noinline)) void bornPassImpl(Part& p, const Tile* t0, const Tile* t1, uint16_t* rows, float* cache,
                                                uint16_t* masks, uint8_t* blocks);
    template <bool PER, bool CUT, bool NECK, bool OBC, bool DERIV, bool STATIC>
    void exactBatch(Part& p, const int* PI, const int* PJ, int np, bool forces);
    template <bool PER, bool CUT, bool NB, bool SALT>
    void pairPass(Part& p, const Tile* t0, const Tile* t1, float* cache, const uint16_t* masks,
                  const uint8_t* blocks);
    template <bool PER, bool CUT, bool NB>
    void pairPassOBC(Part& p, const Tile* t0, const Tile* t1, float* cache, const uint16_t* masks,
                     const uint8_t* blocks);
    template <bool PER, bool CUT, bool NB>
    void energyPass(const Tile* t0, const Tile* t1, const uint8_t* blocks, double* sum);
    double exceptionsAndDispersion(Part& p, bool includeForces, bool dispersion);
    void share(int t, int L);
    void rebalance(int t);
    template <bool PER> void imageAvx512(int c0, int c1, bool needDouble);
    template <bool PER, bool CUT> size_t buildAvx512(Part& p);

    FastStatic st;
    FastStep sp;
    int nt = 1;
    std::vector<Part> parts;
    bool useGather = false;
    AVec<float> rowM0, rowD0, colM0, colD0;
    AVec<double> B, dBdI;
    AVec<float> sr2, sr3;                   // OBC passes A, C: s^2, s^3 per atom
    AVec<float> Bf, invBf, invBfM4L2, dEdIf, KQ, KQg;  // invBfM4L2 = -0.25*log2(e)/B; KQ = -K q; KQg = K q (epsIn - 1/epsOut)
    bool hasNB = false, krfZero = false, sameQ = false, isIcx = false;
    AVec<float> nbCQ, nbQ, nbHS, nbSE, nbSE6;   // ONE_4PI_EPS0 q, q, sigma/2, 2 sqrt(eps), 12 sqrt(eps)
    // SoA nonbonded exceptions for AVX-512 double evaluation (padded to 8)
    AVec<int32_t> nbxI, nbxJ;
    AVec<double> nbxSig, nbxEps4, nbxCQQ;
    // Wrapped double anchors (exact subtraction before float cast) + float cluster bounds for 16-wide periodic tile build
    AVec<double> ancW;
    AVec<float> cenf, halff, clOrPad, clSrPad, clF3Pad, clF2Pad;
    AVec<double> Bpad, qd, nbqd, nbhsd, nbsed;  // double copies for the energy pass
    std::vector<uint16_t> exclBand;             // exclusion masks per (ci, cj - ci <= exclW), row k = j lanes, + exclFar
    std::vector<uint8_t> exclNonEmpty;          // 1 if band slot has any exclusions (else exclRows returns nullptr)
    std::vector<uint64_t> exclFar;              // the other tiles with exclusions: ci << 32 | cj, sorted
    int exclW = -1;
    // Tile (ci <= cj)'s exclusion masks, or nullptr if it has none
    uint16_t* exclRows(int ci, int cj) {
        if (cj - ci <= exclW) {
            const size_t slot = (size_t) ci * (exclW + 1) + (cj - ci);
            return (!st.s.neck && !exclNonEmpty[slot]) ? nullptr : &exclBand[slot * CL];
        }
        if (exclFar.empty())
            return nullptr;
        const uint64_t key = (uint64_t) ci << 32 | cj;
        const auto it = std::lower_bound(exclFar.begin(), exclFar.end(), key);
        if (it == exclFar.end() || *it != key)
            return nullptr;
        return &exclBand[((size_t) st.nc * (exclW + 1) + (it - exclFar.begin())) * CL];
    }
    bool exclLoop = false;                      // excluded pairs' Born terms in exactBatch() instead of the tiles
    // Off-diagonal, every atom valid, no exclusions (excl: exclRows if hasNB), no minimum image: the passes' PLAIN tiles
    bool plainTile(const Tile& t, const uint16_t* excl) const {
        return t.ci != t.cj && !t.wrap && !excl && st.valid[t.ci] == 0xFFFF && st.valid[t.cj] == 0xFFFF;
    }
    AVec<double> dEdId;
    AVec<double> orSr;  // per atom: or, sr, 0, 0 (exactBatch's loads)
    bool prof = getenv("FASTGB_PROFILE") && getenv("FASTGB_PROFILE")[0] == '1';
    uint64_t cyc[4] = {0, 0, 0, 0}, calls = 0, tilesSum = 0, pairsSum = 0, tsc0 = 0, tscStart = 0;
    uint64_t blocksSum[2] = {0, 0};  // row blocks pass A marks for passes B and C (C runs only with forces)
    std::chrono::steady_clock::time_point wall0;
    std::unique_ptr<GBEngine> halfBox;  // reference engine for boxes of ~2 rc (see compute)
};

uint16_t costBC(const Tile& t, bool plain, unsigned blocks);     // GBneck2 passes B + C of a tile
uint16_t costBCOBC(const Tile& t, bool plain, unsigned blocks);  // OBC2 passes B + C of a tile (SPR-fitted)

// The (PER, CUT) pairs runPasses dispatches (periodic, non-periodic cutoff, no cutoff): the pass sources instantiate
// their templates for each.
#define FASTGB_GEOMETRIES(X) X(true, true) X(false, true) X(false, false)

} // namespace FastGB

#endif
