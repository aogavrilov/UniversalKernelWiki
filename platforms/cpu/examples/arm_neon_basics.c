// AArch64 NEON basics: 4-accumulator fp32 dot product, fp16 vector FMA, and flush-to-zero (FPCR.FZ) for subnormals.
// Build: aarch64-linux-gnu-gcc -O2 -march=armv8.2-a+fp16 arm_neon_basics.c -lm -o neon_basics      (native Arm: -mcpu=native)
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float dot_neon(const float* a, const float* b, int n) {
  float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
    s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
  float r = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
  for (; i < n; ++i) r += a[i] * b[i];
  return r;
}

static inline uint64_t get_fpcr(void) { uint64_t v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); return v; }
static inline void set_fpcr(uint64_t v) { __asm__ volatile("msr fpcr, %0" : : "r"(v)); }

// Loading through a pointer keeps the multiply an ordinary memory-reading operation, ordered by the "memory" clobbers below.
__attribute__((noinline)) static float mul_half(volatile float* p) { return *p * 0.5f; }
// With FPCR.FZ=1 FP reads of a subnormal see zero: fmul and fcmp flush their inputs (the float->double fcvt behind printf("%g") was not checked separately; FPCR.AH=1 changes this). GCC happily sinks the
// compare/convert of `before` below the `msr`, which made an earlier version of this test print "FZ off -> 0" although the multiply was exact.
// Rule: classify subnormals by their integer bit pattern (moves and integer ops are never flushed), not with FP compares, once FZ may be on.
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static int is_subnormal_bits(uint32_t u) { return (u & 0x7f800000u) == 0 && (u & 0x007fffffu) != 0; }

int main(void) {
  int bad = 0;
  static const int sizes[] = {0, 3, 16, 17, 1003};
  for (int t = 0; t < 5; ++t) {
    int n = sizes[t];
    float* a = malloc((n + 1) * sizeof(float)); float* b = malloc((n + 1) * sizeof(float)); double ref = 0;
    for (int i = 0; i < n; ++i) { a[i] = (float)(rand() % 21 - 10) * 0.25f; b[i] = (float)(rand() % 17 - 8) * 0.5f; ref += (double)a[i] * b[i]; }
    bad += fabs(dot_neon(a, b, n) - ref) > 1e-3; free(a); free(b);
  }
  printf("neon fp32 dot: %s\n", bad ? "FAIL" : "OK");
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  float16x8_t r = vfmaq_f16(vdupq_n_f16(0.5f), vdupq_n_f16(1.5f), vdupq_n_f16(2.0f));      // 1.5*2 + 0.5 = 3.5 in half precision, 8 lanes
  int ok16 = (float)vgetq_lane_f16(r, 3) == 3.5f; bad += !ok16;
  printf("neon fp16 fma: %s\n", ok16 ? "OK" : "FAIL");
#endif
  volatile float tiny = 1e-39f;                                // subnormal in binary32 (smallest normal is 1.18e-38)
  uint32_t b_off = bits(mul_half(&tiny));                      // default FPCR: gradual underflow, 5e-40 stays a non-zero subnormal
  __asm__ volatile("" ::: "memory");
  set_fpcr(get_fpcr() | (1ull << 24));                         // FPCR.FZ = flush-to-zero (per thread)
  __asm__ volatile("" ::: "memory");
  uint32_t b_on = bits(mul_half(&tiny));                       // FZ on: input subnormal is read as 0, result 0
  set_fpcr(get_fpcr() & ~(1ull << 24));                        // restore: FP environment is global state in the thread
  printf("subnormal product bits: FZ off -> 0x%08x (subnormal: %s) | FZ on -> 0x%08x (zero: %s)\n",
         b_off, is_subnormal_bits(b_off) ? "yes" : "no", b_on, b_on == 0 ? "yes" : "no");
  bad += !(is_subnormal_bits(b_off) && b_on == 0);
  return bad != 0;
}
