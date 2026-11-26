#include "LangevinCore.h"
#include "mt/Pool.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/reference/ReferenceConstraints.h"
#include "openmm/reference/ReferencePlatform.h"
#include "openmm/reference/ReferenceVirtualSites.h"
#include "openmm/reference/SimTKOpenMMRealType.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <map>
#include <random>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

namespace {

struct Cluster {
    int center;
    vector<int> leaves;
    vector<double> dist;
};

} // namespace

void LangevinCore::initialize(const System& system) {
    __builtin_cpu_init();
    if (!(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl")))
        throw OpenMMException("fastgb integrator: needs AVX-512 F/DQ/VL; this CPU lacks them (use the stock "
                              "LangevinMiddleIntegrator)");
    const int n = system.getNumParticles();
    threads = mt::threads();
    rng.resize(32 * threads);
    gauss.resize(threads);
    for (int t = 0; t < threads; t++)
        gauss[t].resize(3 * (range(n, t).second - range(n, t).first) + 16);
    invMass.resize(n);
    mass.resize(n);
    for (int i = 0; i < n; i++) {
        mass[i] = system.getParticleMass(i);
        invMass[i] = mass[i] == 0.0 ? 0.0 : 1.0 / mass[i];
    }
    // Star clusters: group constraints by their non-leaf atom.
    vector<int> degree(n, 0);
    for (int c = 0; c < system.getNumConstraints(); c++) {
        int a, b;
        double d;
        system.getConstraintParameters(c, a, b, d);
        degree[a]++;
        degree[b]++;
    }
    map<int, int> clusterOf;
    vector<Cluster> clusters;
    star = true;
    for (int c = 0; c < system.getNumConstraints() && star; c++) {
        int a, b;
        double d;
        system.getConstraintParameters(c, a, b, d);
        int leaf, center;
        if (degree[b] == 1) {
            leaf = b;
            center = a;
        }
        else if (degree[a] == 1) {
            leaf = a;
            center = b;
        }
        else {
            star = false;
            break;
        }
        if (invMass[leaf] == 0.0 || invMass[center] == 0.0)
            star = false;
        auto it = clusterOf.find(center);
        if (it == clusterOf.end()) {
            clusterOf[center] = (int) clusters.size();
            clusters.push_back({center, {}, {}});
            it = clusterOf.find(center);
        }
        clusters[it->second].leaves.push_back(leaf);
        clusters[it->second].dist.push_back(d);
        if (clusters[it->second].leaves.size() > 8)
            star = false;
    }
    for (int i = 0; i < n && star; i++)
        if (system.isVirtualSite(i))
            star = false;  // keep it simple: virtual sites use OpenMM's own path
    stars.clear();
    for (int k = 1; k <= 8 && star; k++) {
        vector<const Cluster*> list;
        for (const Cluster& cl : clusters)
            if ((int) cl.leaves.size() == k)
                list.push_back(&cl);
        if (list.empty())
            continue;
        StarGroup g;
        g.k = k;
        g.vectors = ((int) list.size() + 7) / 8;
        g.idx3.resize(g.vectors * (k + 1) * 8);
        g.w.resize(g.vectors * (k + 1) * 8);
        g.d2.resize(g.vectors * k * 8);
        for (int lane = 0; lane < g.vectors * 8; lane++) {
            const Cluster& cl = *list[min(lane, (int) list.size() - 1)];
            const int v = lane / 8, l = lane % 8;
            for (int s = 0; s <= k; s++) {
                const int atom = s == 0 ? cl.center : cl.leaves[s - 1];
                g.idx3[(v * (k + 1) + s) * 8 + l] = 3 * atom;
                g.w[(v * (k + 1) + s) * 8 + l] = invMass[atom];
            }
            for (int s = 0; s < k; s++)
                g.d2[(v * k + s) * 8 + l] = cl.dist[s] * cl.dist[s];
        }
        stars.push_back(move(g));
    }
}

void LangevinCore::seed(int seed, long long stepCount) {
    uint64_t v = seed == 0 ? (uint64_t) chrono::high_resolution_clock::now().time_since_epoch().count() ^ random_device{}()
                           : (uint64_t) seed ^ (uint64_t) stepCount * 0xd1b54a32d192ed03ULL;
    for (uint64_t& x : rng) {  // splitmix64
        uint64_t z = (v += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        x = z ^ (z >> 31);
    }
}

// Thread t's atoms, in multiples of 8 (a 16-byte aligned Vec3 array shares one cache line per thread boundary).
pair<int, int> LangevinCore::range(int n, int t) const {
    return {n * t / threads / 8 * 8, t + 1 == threads ? n : n * (t + 1) / threads / 8 * 8};
}

bool LangevinCore::step(ContextImpl& context, const LangevinMiddleIntegrator& integrator, int cmFrequency,
                        bool prepareNext) {
    ReferencePlatform::PlatformData& data = *static_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
    vector<Vec3>& x = *data.positions;
    vector<Vec3>& v = *data.velocities;
    vector<Vec3>& F = *data.forces;
    const int n = (int) x.size();
    const double dt = integrator.getStepSize(), halfdt = 0.5 * dt;
    const double kT = BOLTZ * integrator.getTemperature();
    const double vscale = exp(-dt * integrator.getFriction()), noisescale = sqrt(1 - vscale * vscale);
    const double tol = integrator.getConstraintTolerance();
    ReferenceConstraintAlgorithm* fallback = (!star && data.constraints) ? data.constraints : nullptr;
    const double* X = reinterpret_cast<const double*>(x.data());
    xp.resize(n);
    oldx.resize(n);
    atomic<const char*> failed{nullptr};
    atomic<bool> nan{false};
    const bool removeCM = cmFrequency > 0 && data.stepCount % cmFrequency == 0;
    cm.resize(8 * threads);
    auto check = [&](bool ok, const char* what) {  // one thread: throw at once; more: after the region
        if (!ok && threads == 1)
            throw OpenMMException(what);
        if (!ok)
            failed = what;
    };
    auto body = [&](int t) {
        const int i0 = range(n, t).first, i1 = range(n, t).second;
        if (removeCM) {  // ReferenceRemoveCMMotionKernel::execute, from the partial sums of the previous step's region
            double P[4] = {0.0, 0.0, 0.0, 0.0};
            for (int q = 0; q < threads; q++)
                for (int k = 0; k < 4; k++)
                    P[k] += cm[8 * q + k];
            const Vec3 vcm(P[0] / P[3], P[1] / P[3], P[2] / P[3]);
            for (int i = i0; i < i1; i++)
                if (mass[i] != 0.0)
                    v[i] -= vcm;
        }
        // 1st update
        for (int i = i0; i < i1; i++)
            if (invMass[i] != 0.0)
                v[i] += F[i] * (dt * invMass[i]);
        mt::barrier(threads);
        for (const StarGroup& g : stars)
            check(starVelocitiesAvx512(g, g.vectors * t / threads, g.vectors * (t + 1) / threads, X,
                                       reinterpret_cast<double*>(v.data())),
                  "fastgb integrator: singular velocity constraint system");
        if (fallback) {
            mt::barrier(threads);
            if (t == 0)
                fallback->applyToVelocities(x, v, invMass, tol);
        }
        // 2nd update
        gaussiansAvx512(&rng[32 * t], gauss[t].data(), 3 * (i1 - i0));
        mt::barrier(threads);
        for (int i = i0; i < i1; i++) {
            if (invMass[i] != 0.0) {
                const double* g = &gauss[t][3 * (i - i0)];
                xp[i] = x[i] + v[i] * halfdt;
                v[i] = v[i] * vscale + Vec3(g[0], g[1], g[2]) * (noisescale * sqrt(kT * invMass[i]));
                xp[i] = xp[i] + v[i] * halfdt;
                oldx[i] = xp[i];
            }
            else
                xp[i] = oldx[i] = x[i];
        }
        mt::barrier(threads);
        for (const StarGroup& g : stars)
            check(starPositionsAvx512(g, g.vectors * t / threads, g.vectors * (t + 1) / threads, X,
                                      reinterpret_cast<double*>(xp.data())),
                  "fastgb integrator: singular constraint system");
        if (fallback) {
            mt::barrier(threads);
            if (t == 0)
                fallback->apply(x, xp, invMass, tol);
        }
        mt::barrier(threads);
        // 3rd update
        for (int i = i0; i < i1; i++)
            if (invMass[i] != 0.0) {
                v[i] += (xp[i] - oldx[i]) / dt;
                x[i] = xp[i];
            }
        if (prepareNext) {
            bool bad = false;
            double* p = &cm[8 * t];
            p[0] = p[1] = p[2] = p[3] = 0.0;
            for (int i = i0; i < i1; i++) {
                bad |= x[i][0] != x[i][0] || x[i][1] != x[i][1] || x[i][2] != x[i][2];
                F[i] = Vec3();
                for (int k = 0; k < 3; k++)
                    p[k] += mass[i] * v[i][k];
                p[3] += mass[i];
            }
            if (bad)
                nan = true;
        }
    };
    mt::run(threads, body);
    if (failed)
        throw OpenMMException(failed.load());
    if (data.virtualSites)
        data.virtualSites->computePositions(context.getSystem(), x, data.periodicBoxVectors);
    data.time += dt;
    data.stepCount++;
    return prepareNext && !nan;
}

double LangevinCore::kineticEnergy(const vector<Vec3>& v) const {
    double e = 0.0;
    for (size_t i = 0; i < v.size(); i++)
        if (mass[i] > 0)
            e += mass[i] * v[i].dot(v[i]);
    return 0.5 * e;
}
