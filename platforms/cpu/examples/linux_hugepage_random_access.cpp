// Random reads over a 1 GiB buffer with 4 KiB pages vs transparent huge pages (madvise). Linux only.
// Build: g++ -O2 linux_hugepage_random_access.cpp -o hugepage        Needs /sys/kernel/mm/transparent_hugepage/enabled = always|madvise
#include <sys/mman.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

static long anon_huge_kb() {                       // how much of this process is really backed by huge pages
  std::ifstream f("/proc/self/smaps_rollup"); std::string k; long v = 0;
  while (f >> k) { if (k == "AnonHugePages:") { f >> v; return v; } f.ignore(1 << 20, '\n'); }
  return -1;
}

static double run(bool huge) {
  const size_t bytes = 1ull << 30, n = bytes / sizeof(uint64_t);
  void* p = mmap(nullptr, bytes + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  uint64_t* a = (uint64_t*)(((uintptr_t)p + (2 << 20) - 1) & ~(uintptr_t)((2 << 20) - 1));    // 2 MiB aligned
  if (huge) madvise(a, bytes, MADV_HUGEPAGE); else madvise(a, bytes, MADV_NOHUGEPAGE);
  uint64_t x = 88172645463325252ull;
  for (size_t i = 0; i < n; ++i) a[i] = i;                                                     // touch every page (first-touch allocation)
  long kb = anon_huge_kb();
  auto t0 = std::chrono::steady_clock::now();
  uint64_t sum = 0;
  for (int i = 0; i < 40'000'000; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; sum += a[x % n]; }   // independent random loads (TLB-miss bound)
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("%-10s AnonHugePages=%7ld kB  40M random loads: %.2f s (%.0f ns/load)  [%llu]\n", huge ? "THP" : "4K pages", kb, s, s / 40e6 * 1e9, (unsigned long long)(sum & 1));
  munmap(p, bytes + (2 << 20));
  return s;
}

int main() { double a = run(false), b = run(true); std::printf("speed-up with huge pages: %.2fx\n", a / b); }
