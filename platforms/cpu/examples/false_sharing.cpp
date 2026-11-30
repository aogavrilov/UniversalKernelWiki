// False sharing: two threads each increment their own counter; counters 4 B apart vs padded to 64 B vs 128 B.
// Build: g++ -O2 -pthread false_sharing.cpp -o false_sharing      (needs >= 2 physical cores that do not share an L1)
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

template <size_t Pad> struct Counters { alignas(128) struct { alignas(Pad ? Pad : 4) volatile long v; char pad[Pad ? Pad - sizeof(long) : 0]; } c[2]; };

template <size_t Pad> static double run() {
  static Counters<Pad> cs;
  const long N = 200'000'000;
  auto work = [&](int id) { for (long i = 0; i < N; ++i) cs.c[id].v = cs.c[id].v + 1; };
  auto t0 = std::chrono::steady_clock::now();
  std::thread a(work, 0), b(work, 1); a.join(); b.join();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
  struct Adj { volatile long v[2]; };            // adjacent 8-byte counters, same cache line
  static Adj adj;
  const long N = 200'000'000;
  auto work = [&](int id) { for (long i = 0; i < N; ++i) adj.v[id] = adj.v[id] + 1; };
  auto t0 = std::chrono::steady_clock::now();
  std::thread a(work, 0), b(work, 1); a.join(); b.join();
  double t_adj = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("adjacent (same line) : %.2f s\npadded to 64 B       : %.2f s\npadded to 128 B      : %.2f s\n", t_adj, run<64>(), run<128>());
}
