// Thread pool and barrier behind mt::run (see Pool.h).
#include "Pool.h"
#include "openmm/OpenMMException.h"
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

using namespace std;

namespace {

struct alignas(64) Word {  // one cache line per shared word
    atomic<uint32_t> v{0};
};

struct Pool {
    mutex busy;  // one region at a time
    vector<thread> workers;
    int n = 1;  // threads per region: the caller and n-1 workers
    chrono::microseconds spin{0};
    void (*fn)(void*, int) = nullptr;
    void* ctx = nullptr;
    bool stop = false;
    Word gen, done, arrived, barGen;
    atomic<int> sleepers{0};

    ~Pool() { resize(1); }

    // Returns once w != old. Spins first (during MD, regions and barriers follow each other within microseconds), then
    // yields the CPU for 2 ms (oversubscribed: no spinning at all), then sleeps on the futex until wake().
    void wait(const atomic<uint32_t>& w, uint32_t old) {
        using clock = chrono::steady_clock;
        const clock::time_point yieldFrom = clock::now() + spin, sleepFrom = yieldFrom + chrono::milliseconds(2);
        while (w.load(memory_order_acquire) == old) {
            const clock::time_point now = clock::now();
            if (now < yieldFrom)
                for (int i = 0; i < 64 && w.load(memory_order_relaxed) == old; i++)
                    _mm_pause();
            else if (now < sleepFrom)
                sched_yield();
            else {
                sleepers.fetch_add(1);  // seq_cst, as the writer's change of w: wake() sees us or we see its value
                while (w.load() == old)
                    syscall(SYS_futex, &w, FUTEX_WAIT_PRIVATE, old, nullptr, nullptr, 0);
                sleepers.fetch_sub(1);
            }
        }
    }

    void wake(atomic<uint32_t>& w) {  // after a seq_cst change of w
        if (sleepers.load())
            syscall(SYS_futex, &w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
    }

    void work(int t, uint32_t seen) {
        for (;;) {
            wait(gen.v, seen);
            seen = gen.v.load(memory_order_acquire);
            if (stop)
                return;
            fn(ctx, t);
            if (done.v.fetch_add(1) + 1 == (uint32_t) n - 1)
                wake(done.v);
        }
    }

    void resize(int m) {
        stop = true;
        gen.v.fetch_add(1);
        wake(gen.v);
        for (thread& w : workers)
            w.join();
        workers.clear();
        stop = false;
        n = m;
        cpu_set_t set;  // no spinning if the caller's CPUs are fewer than the threads
        spin = sched_getaffinity(0, sizeof set, &set) == 0 && CPU_COUNT(&set) >= n ? chrono::microseconds(250)
                                                                                    : chrono::microseconds(0);
        for (int t = 1; t < n; t++)
            workers.emplace_back(&Pool::work, this, t, gen.v.load());
        // Thread t (the caller: t = 0) on the t-th CPU of the process's set: by default when the set has exactly n CPUs
        // (a Slurm task with -c n; with more, another process may pin to the same CPUs), FASTGB_PIN=1 / 0 forces it
        // on (with >= n CPUs) / off. SPR, 8 threads, shared node: pep128 -24...-32 %, pep256 -18...-24 % per step.
        const char* pin = getenv("FASTGB_PIN");
        if (n > 1 && (pin && *pin ? pin[0] == '1' && CPU_COUNT(&set) >= n : CPU_COUNT(&set) == n))
            for (int t = 0, c = 0; t < n; t++, c++) {
                while (!CPU_ISSET(c, &set))
                    c++;
                cpu_set_t one;
                CPU_ZERO(&one);
                CPU_SET(c, &one);
                pthread_setaffinity_np(t ? workers[t - 1].native_handle() : pthread_self(), sizeof one, &one);
            }
    }
};

Pool pool;
const bool profileWaits = getenv("FASTGB_PROFILE") && getenv("FASTGB_PROFILE")[0] == '1';
thread_local uint64_t waitTsc = 0;

} // namespace

uint64_t FastGB::mt::takeWaitTsc() {
    const uint64_t w = waitTsc;
    waitTsc = 0;
    return w;
}

int FastGB::mt::threads() {
    const char* s = getenv("FASTGB_THREADS");
    if (!s || !*s)
        return 1;
    char* end;
    const long v = strtol(s, &end, 10);
    if (*end || v < 1 || v > 1024)
        throw OpenMM::OpenMMException(string("FASTGB_THREADS must be an integer in 1..1024, not '") + s + "'");
    return (int) v;
}

void FastGB::mt::region(int n, void (*fn)(void*, int), void* ctx) {
    lock_guard<mutex> lock(pool.busy);
    if (pool.n != n)
        pool.resize(n);
    pool.fn = fn;
    pool.ctx = ctx;
    pool.done.v.store(0, memory_order_relaxed);
    pool.gen.v.fetch_add(1);
    pool.wake(pool.gen.v);
    fn(ctx, 0);
    for (uint32_t d; (d = pool.done.v.load(memory_order_acquire)) != (uint32_t) n - 1;)
        pool.wait(pool.done.v, d);
}

void FastGB::mt::barrierAll() {
    const uint64_t t0 = profileWaits ? __rdtsc() : 0;
    const uint32_t g = pool.barGen.v.load(memory_order_acquire);
    if (pool.arrived.v.fetch_add(1, memory_order_acq_rel) + 1 == (uint32_t) pool.n) {
        pool.arrived.v.store(0, memory_order_relaxed);
        pool.barGen.v.fetch_add(1);
        pool.wake(pool.barGen.v);
    }
    else
        pool.wait(pool.barGen.v, g);
    if (profileWaits)
        waitTsc += __rdtsc() - t0;
}
