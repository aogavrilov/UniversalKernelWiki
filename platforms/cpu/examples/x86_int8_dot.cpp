// u8 x s8 -> s32 dot products: AVX-512 VNNI (vpdpbusd), AVX-VNNI (ymm), and the AVX2 maddubs path with its saturation trap.
// Build: g++ -O2 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mavxvnni -mavx2 x86_int8_dot.cpp -o int8_dot
#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int32_t ref_dot(const uint8_t* a, const int8_t* b, int n) { int32_t s = 0; for (int i = 0; i < n; ++i) s += (int)a[i] * (int)b[i]; return s; }

#ifdef __AVX512VNNI__
static int32_t dot_vnni512(const uint8_t* a, const int8_t* b, int n) {              // n multiple of 64
  __m512i acc = _mm512_setzero_si512();
  for (int i = 0; i < n; i += 64)
    acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));   // 64 MACs, no saturation
  return _mm512_reduce_add_epi32(acc);
}
#endif
#ifdef __AVXVNNI__
static int32_t dot_avxvnni(const uint8_t* a, const int8_t* b, int n) {              // n multiple of 32
  __m256i acc = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 32)
    acc = _mm256_dpbusd_avx_epi32(acc, _mm256_loadu_si256((const __m256i*)(a + i)), _mm256_loadu_si256((const __m256i*)(b + i)));
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E)); s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
}
#endif
static int32_t dot_avx2_maddubs(const uint8_t* a, const int8_t* b, int n) {        // n multiple of 32
  __m256i acc = _mm256_setzero_si256(), ones = _mm256_set1_epi16(1);
  for (int i = 0; i < n; i += 32) {
    __m256i p16 = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(a + i)), _mm256_loadu_si256((const __m256i*)(b + i)));  // pair sums SATURATE to int16
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
  }
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E)); s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
  return _mm_cvtsi128_si32(s);
}

int main() {
  const int n = 4096;
  std::vector<uint8_t> a(n); std::vector<int8_t> b(n);
  int bad = 0;
  // 1) moderate values: every path must match the scalar reference
  for (int i = 0; i < n; ++i) { a[i] = rand() % 100; b[i] = (int8_t)(rand() % 100 - 50); }
  int32_t r = ref_dot(a.data(), b.data(), n);
  std::printf("moderate values: ref=%d\n", r);
#ifdef __AVX512VNNI__
  { int32_t v = dot_vnni512(a.data(), b.data(), n); std::printf("  vnni512   %d %s\n", v, v == r ? "OK" : "FAIL"); bad += v != r; }
#endif
#ifdef __AVXVNNI__
  { int32_t v = dot_avxvnni(a.data(), b.data(), n); std::printf("  avx-vnni  %d %s\n", v, v == r ? "OK" : "FAIL"); bad += v != r; }
#endif
  { int32_t v = dot_avx2_maddubs(a.data(), b.data(), n); std::printf("  avx2      %d %s\n", v, v == r ? "OK" : "FAIL"); bad += v != r; }
  // 2) extreme values: u8=255, s8=127 -> adjacent pair sum 64770 > 32767: maddubs saturates, VNNI does not
  for (int i = 0; i < n; ++i) { a[i] = 255; b[i] = 127; }
  r = ref_dot(a.data(), b.data(), n);
  std::printf("extreme values (255 x 127): ref=%d\n", r);
#ifdef __AVX512VNNI__
  { int32_t v = dot_vnni512(a.data(), b.data(), n); std::printf("  vnni512   %d %s\n", v, v == r ? "OK (exact)" : "FAIL"); bad += v != r; }
#endif
  { int32_t v = dot_avx2_maddubs(a.data(), b.data(), n); std::printf("  avx2      %d %s\n", v, v == r ? "exact" : "WRONG: saturated (expected trap)"); }
  return bad ? 1 : 0;
}
