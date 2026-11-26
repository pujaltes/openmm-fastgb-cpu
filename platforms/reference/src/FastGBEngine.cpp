// impl="fast": dispatch to the AVX-512 kernel after a runtime CPUID check (never SIGILL on older CPUs).
#include "GBEngine.h"
#include "openmm/OpenMMException.h"

std::unique_ptr<FastGB::GBEngine> FastGB::makeFastEngine(const GBSetup& setup) {
    __builtin_cpu_init();
    if (!(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq")
          && __builtin_cpu_supports("avx512vl")))
        throw OpenMM::OpenMMException("FastGBForce: impl='fast' needs AVX-512 F/BW/DQ/VL; this CPU lacks them "
                                      "(use impl='scalar' or 'reference')");
    return makeAvx512Engine(setup);
}
