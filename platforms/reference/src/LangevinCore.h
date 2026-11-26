#ifndef FASTGB_LANGEVINCORE_H_
#define FASTGB_LANGEVINCORE_H_

// LangevinMiddle update on the Reference/CPU platform data for FastLangevinMiddleIntegrator:
// (1) the same update as ReferenceLangevinMiddleDynamics, (2) a fast RNG (8 xoshiro256++
// streams + Marsaglia polar Gaussians on AVX-512; statistically equivalent, a different stream), (3) an exact solver
// for "star" constraint topologies (HBonds: every constraint has a leaf atom used by no other constraint), 8 clusters
// of the same size per vector. Corrections act along the same vectors as OpenMM's CCMA (old bond vectors for
// positions, current ones for velocities) and converge to 1e-12 relative instead of CCMA's tolerance. Any other
// constraint topology uses OpenMM's own constraint algorithm. Needs AVX-512 (initialize throws otherwise).
// Threads (FASTGB_THREADS): atoms and star vectors split evenly, one random stream per thread (thread 0's is the
// single-thread stream).
#include "FastCommon.h"
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/System.h"
#include "openmm/Vec3.h"
#include <cstdint>
#include <utility>
#include <vector>

namespace FastGB {

// Star clusters with k leaves, 8 per vector (lanes = clusters; the last vector repeats its last cluster).
struct StarGroup {
    int k = 0, vectors = 0;
    AVec<int32_t> idx3;  // [vector][slot][lane]: 3 * atom index; slot 0 = center, 1..k = leaves
    AVec<double> w;      // [vector][slot][lane]: inverse masses
    AVec<double> d2;     // [vector][leaf][lane]: squared constraint distances
};

// AVX-512 kernels (platforms/fast/src/Avx512Langevin.cpp). Coordinates are Vec3 arrays seen as doubles. They do not
// throw (that would compile library code with AVX-512 flags): the solvers return false on a singular system.
// The star solvers handle the vectors [b0, b1) of g.
void gaussiansAvx512(uint64_t* rng, double* out, int n);  // rng: 4 x 8 words; writes up to out[n + 15]
bool starVelocitiesAvx512(const StarGroup& g, int b0, int b1, const double* x, double* v);  // (v_l - v_c).(x_l - x_c) = 0
bool starPositionsAvx512(const StarGroup& g, int b0, int b1, const double* x, double* xp);  // |xp_l - xp_c| = d along x_l - x_c

class LangevinCore {
public:
    void initialize(const OpenMM::System& system);
    // Seed 0 picks a random seed (like OpenMM); otherwise the stream is a function of (seed, stepCount).
    void seed(int seed, long long stepCount);
    // One step from the current forces: positions, velocities, time and step count in the platform data. First, if
    // cmFrequency > 0, CMMotionRemover's update of this step (stock formula; sums in thread order, from the partial
    // momenta of the previous call, which must have had prepareNext). If prepareNext, then zeroes the forces, sums
    // each thread's momentum and returns whether the new positions are free of NaN (the next force evaluation's checks).
    bool step(OpenMM::ContextImpl& context, const OpenMM::LangevinMiddleIntegrator& integrator, int cmFrequency = 0,
              bool prepareNext = false);
    double kineticEnergy(const std::vector<OpenMM::Vec3>& v) const;

private:
    std::pair<int, int> range(int n, int t) const;
    std::vector<double> mass, invMass;
    std::vector<std::vector<double> > gauss;  // per thread
    std::vector<StarGroup> stars;
    std::vector<OpenMM::Vec3> xp, oldx;
    bool star = true;
    int threads = 1;
    std::vector<uint64_t> rng;  // 32 words per thread
    std::vector<double> cm;     // per thread: momentum x, y, z and mass of its atoms (8 doubles: one cache line)
};

} // namespace FastGB

#endif
