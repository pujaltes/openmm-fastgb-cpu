#ifndef FASTGB_BONDEDDATA_H_
#define FASTGB_BONDEDDATA_H_
// SoA bonded-term data for the AVX-512 path (padded to multiples of BONDED_STEP; padding lanes use atom n: a zero row
// of P4, whose force row is never read).
#include "FastCommon.h"
#include "openmm/Vec3.h"
#include <vector>

namespace FastGB {

constexpr int BONDED_STEP = 16;  // terms per step of the AVX-512 loops (2 vectors)

struct BondedData {
    int nAngles = 0, nQuartets = 0, maxM = 0;
    AVec<int32_t> aA, aB, aC, tA, tB, tC, tD;
    AVec<double> aTheta0, aK, tC0;
    std::vector<AVec<double> > tAm, tBm;  // [m-1][quartet]: sum k cos(delta), sum k sin(delta) over terms with n = m
    AVec<double> P4, F4;  // positions (copied on every evaluation) and forces as 32-byte rows x, y, z, 0 (n + 1 rows)
    // Threads (FASTGB_THREADS). Thread t: angles [a0, a1), torsions [q0, q1) (multiples of BONDED_STEP), the atoms
    // [lo, hi) they touch, its forces there (rows as in F4) and energy (set up on the first evaluation).
    struct Share { int a0, a1, q0, q1, lo, hi; AVec<double> F; double e; };
    int threads = 1;
    std::vector<Share> share;
};

// Angles and torsions; returns their energy and adds forces. Defined in platforms/fast (AVX-512 flags).
double bondedAvx512(BondedData& b, const std::vector<OpenMM::Vec3>& pos, std::vector<OpenMM::Vec3>& forces);

} // namespace FastGB

#endif
