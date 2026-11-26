#ifndef FASTGB_MT_POOL_H_
#define FASTGB_MT_POOL_H_

#include <cstdint>

// Opt-in multithreading for large systems: FASTGB_THREADS=N (unset: 1, the single-thread code path, no pool). One
// process-wide pool of N-1 workers; between regions they spin, then yield, then sleep. With exactly N CPUs in the
// process's set (or FASTGB_PIN=1) every thread, the caller included, is pinned to its own CPU (Pool.cpp).
// Callers give every thread a fixed share of the work and reduce in a fixed order, so results depend only on N.
namespace FastGB {
namespace mt {

int threads();  // FASTGB_THREADS, read when an engine or kernel is created

void region(int n, void (*fn)(void*, int), void* ctx);
void barrierAll();
uint64_t takeWaitTsc();  // FASTGB_PROFILE=1: TSC cycles the calling thread spent in barriers since its last call

// Runs f(t) for t = 0 .. n-1 (t = 0 on the calling thread) and returns when all are done. One region at a time per
// process; an exception escaping f terminates the process.
template <class F>
void run(int n, F& f) {
    if (n == 1)
        f(0);
    else
        region(n, [](void* c, int t) noexcept { (*static_cast<F*>(c))(t); }, &f);
}

// Inside run(n, f): returns when all n threads have called it.
inline void barrier(int n) {
    if (n > 1)
        barrierAll();
}

} // namespace mt
} // namespace FastGB

#endif
