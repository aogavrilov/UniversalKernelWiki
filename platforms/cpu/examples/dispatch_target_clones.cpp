// Runtime dispatch two ways: (1) GCC/Clang function multiversioning with target_clones (the loader's ifunc picks the best clone),
// (2) a hand-written resolver that picks a function pointer once. Both pick the best ISA of the machine they run on.
// Build: g++ -O3 dispatch_target_clones.cpp -o dispatch     (NO -march flag: the binary stays portable)  Inspect: nm -C dispatch | grep scale
#include <cstdio>
#include <vector>

// (1) one source, three compiled bodies: scale.avx512f, scale.avx2, scale.default (+ a resolver)
__attribute__((target_clones("avx512f", "avx2", "default")))
void scale(float* a, int n, float k) { for (int i = 0; i < n; ++i) a[i] *= k; }

// (2) manual dispatch: each body is compiled for its own ISA with the target attribute
__attribute__((target("avx512f"))) static const char* isa_avx512() { return "avx512f"; }
__attribute__((target("avx2,fma"))) static const char* isa_avx2() { return "avx2+fma"; }
static const char* isa_base() { return "baseline x86-64"; }

using Fn = const char* (*)();
static Fn resolve() {
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f")) return isa_avx512;
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return isa_avx2;
  return isa_base;
}

int main() {
  static const Fn chosen = resolve();                  // resolved once, then a plain indirect call
  std::vector<float> v(1000, 2.0f);
  scale(v.data(), (int)v.size(), 1.5f);
  std::printf("manual resolver chose: %s | scale() result %.1f (expected 3.0) %s\n", chosen(), v[999], v[999] == 3.0f ? "OK" : "FAIL");
  return v[999] != 3.0f;
}
