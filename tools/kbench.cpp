// Kernel microbenchmark: runs one engine on stored configurations, no OpenMM integrator or Python in the loop.
// Usage: kbench SYSTEM.xml POSITIONS.bin [ITER] [IMPL] [--frames K] [--dump FILE] [--tiles FILE] [--threads N]
//   POSITIONS.bin: frames of N*3 doubles, then 3 box edges or 0; the timed loop cycles through the first K (default 1).
//   --dump FILE: after the timed loop, one evaluation per frame: energy (double) + forces (N*3 doubles), raw.
//   --tiles FILE: instead of timing, the tile list of each frame (tests/test_tiles.py): a line "cutoff neck rNeckMax
//   cl", where cl lists each cluster's largest or and |s|, then per frame one line per tile "ci cj sx sy sz neck close far4 wrap" and an empty line.
//   --threads N: sets FASTGB_THREADS=N for the engine.
// Build: cmake -S . -B build -DFASTGB_BUILD_TOOLS=ON && cmake --build build. FASTGB_PROFILE=1 prints per-pass timings.
#include "FastCommon.h"
#include "FastGBForce.h"
#include "GBEngine.h"
#include "openmm/System.h"
#include "openmm/serialization/XmlSerializer.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace FastGB;
using namespace OpenMM;

static_assert(sizeof(Vec3) == 3 * sizeof(double), "Vec3 layout (raw dump)");

struct Frame {
    std::vector<Vec3> pos;
    Vec3 box[3];
};

int main(int argc, char** argv) {
    std::vector<const char*> args;
    const char* dump = nullptr;
    const char* tiles = nullptr;
    int nframes = 1;
    bool bad = false;
    for (int a = 1; a < argc; a++) {
        const std::string s = argv[a];
        if (s == "--dump" && a + 1 < argc)
            dump = argv[++a];
        else if (s == "--tiles" && a + 1 < argc)
            tiles = argv[++a];
        else if (s == "--frames" && a + 1 < argc)
            nframes = atoi(argv[++a]);
        else if (s == "--threads" && a + 1 < argc)
            setenv("FASTGB_THREADS", argv[++a], 1);
        else if (s.compare(0, 2, "--") == 0)
            bad = true;  // unknown option, or one without its value
        else
            args.push_back(argv[a]);
    }
    if (bad || args.size() < 2 || nframes < 1) {
        fprintf(stderr, "usage: kbench SYSTEM.xml POSITIONS.bin [ITER] [IMPL] [--frames K] [--dump FILE] "
                        "[--tiles FILE] [--threads N]\n");
        return 1;
    }
    const int iter = args.size() > 2 ? atoi(args[2]) : 200;
    const std::string impl = args.size() > 3 ? args[3] : "fast";
    std::ifstream in(args[0]);
    std::stringstream ss;
    ss << in.rdbuf();
    std::istringstream xml(ss.str());
    System* system = XmlSerializer::deserialize<System>(xml);
    const FastGBForce* force = nullptr;
    for (int i = 0; i < system->getNumForces(); i++)
        if ((force = dynamic_cast<const FastGBForce*>(&system->getForce(i))))
            break;
    if (!force) {
        fprintf(stderr, "no FastGBForce in %s\n", args[0]);
        return 1;
    }
    const int n = system->getNumParticles();
    std::vector<Frame> frames(nframes);
    std::ifstream pf(args[1], std::ios::binary);
    std::vector<double> buf(3 * n + 3);
    for (Frame& f : frames) {
        if (!pf.read((char*) buf.data(), buf.size() * sizeof(double))) {
            fprintf(stderr, "%s holds fewer than %d frames of %d atoms\n", args[1], nframes, n);
            return 1;
        }
        for (int i = 0; i < n; i++)
            f.pos.emplace_back(buf[3 * i], buf[3 * i + 1], buf[3 * i + 2]);
        for (int k = 0; k < 3; k++)
            f.box[k][k] = buf[3 * n + k];
    }
    std::vector<Vec3> forces(n);
    GBSetup setup = GBSetup::fromForce(*force, *system);
    if (tiles) {
        FastStatic st;
        st.init(setup, 1);
        FastStep sp;
        FILE* f = fopen(tiles, "w");
        if (!f) {
            fprintf(stderr, "cannot write %s\n", tiles);
            return 1;
        }
        fprintf(f, "%.17g %d %.9g", st.cutoff ? st.s.cutoff : INFINITY, st.s.neck, st.rNeckMax);
        for (int c = 0; c < st.nc; c++)
            fprintf(f, " %.9g %.9g", st.clOr[c], st.clSr[c]);
        fprintf(f, "\n");
        for (const Frame& fr : frames) {
            sp.prepare(st, fr.pos, fr.box);
            for (const Tile& t : sp.tiles) {
                double sd[3];
                sp.tileShiftD(st, t.ci, t.cj, sd);
                fprintf(f, "%d %d %.17g %.17g %.17g %d %d %d %d\n", t.ci, t.cj, sd[0], sd[1], sd[2], (int) t.neck,
                        (int) t.close, (int) t.far4, (int) t.wrap);
            }
            fprintf(f, "\n");
        }
        fclose(f);
        delete system;
        return 0;
    }
    std::unique_ptr<GBEngine> engine = impl == "reference" ? makeReferenceEngine(setup)
                                       : impl == "scalar" ? makeScalarEngine(setup) : makeFastEngine(setup);
    for (int k = 0; k < 3; k++)
        engine->compute(frames[k % nframes].pos, frames[k % nframes].box, forces, true, false);
    const double e = engine->compute(frames[0].pos, frames[0].box, forces, true, true);
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < iter; k++)
        engine->compute(frames[k % nframes].pos, frames[k % nframes].box, forces, true, false);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iter;
    if (dump) {
        std::ofstream out(dump, std::ios::binary);
        for (const Frame& f : frames) {
            std::vector<Vec3> fd(n);
            const double ed = engine->compute(f.pos, f.box, fd, true, true);
            out.write((const char*) &ed, sizeof(double));
            out.write((const char*) fd.data(), n * sizeof(Vec3));
        }
        if (!out) {
            fprintf(stderr, "cannot write %s\n", dump);
            return 1;
        }
    }
    printf("{\"atoms\": %d, \"impl\": \"%s\", \"us_per_eval\": %.2f, \"energy\": %.6f}\n", n, impl.c_str(), us, e);
    engine.reset();
    delete system;
    return 0;
}
